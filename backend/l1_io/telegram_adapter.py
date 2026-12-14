from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from backend.l1_io.channels import (
    ApprovalRequest,
    ChannelBridge,
    IncomingMessage,
    Reply,
    decode_voice_note,
)

if TYPE_CHECKING:
    from telegram.ext import Application

logger = logging.getLogger(__name__)

MAX_TEXT = 4096
MAX_VOICE_BYTES = 20 * 1024 * 1024
CALLBACK_PREFIX = "perm"


@dataclass(slots=True)
class _Prompt:
    chat_id: str
    message_id: int
    text: str


def approval_keyboard(call_id: str) -> Any:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Approve", callback_data=f"{CALLBACK_PREFIX}:{call_id}:y"),
                InlineKeyboardButton("Deny", callback_data=f"{CALLBACK_PREFIX}:{call_id}:n"),
            ]
        ]
    )


def parse_callback(data: str | None) -> tuple[str, bool] | None:
    parts = (data or "").split(":")
    if len(parts) != 3 or parts[0] != CALLBACK_PREFIX or parts[2] not in {"y", "n"}:
        return None
    return parts[1], parts[2] == "y"


def split_text(text: str, limit: int = MAX_TEXT) -> list[str]:
    text = text or " "
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    chunks.append(text)
    return chunks


class TelegramAdapter:
    name = "telegram"

    def __init__(self, token: str, *, bot: Any = None) -> None:
        self._token = token
        self._app: Application | None = None
        self.bot = bot
        self.bridge: ChannelBridge | None = None
        self._prompts: dict[str, list[_Prompt]] = {}

    def build_application(self) -> Application:
        from telegram.ext import (
            ApplicationBuilder,
            CallbackQueryHandler,
            MessageHandler,
            filters,
        )

        app = ApplicationBuilder().token(self._token).concurrent_updates(True).build()
        app.add_handler(
            MessageHandler(filters.TEXT | filters.VOICE | filters.AUDIO, self.on_message)
        )
        app.add_handler(CallbackQueryHandler(self.on_callback, pattern=rf"^{CALLBACK_PREFIX}:"))
        app.add_error_handler(self._on_error)
        return app

    async def start(self, bridge: ChannelBridge) -> None:
        self.bridge = bridge
        if self.bot is not None:
            return
        self._app = self.build_application()
        await self._app.initialize()
        self.bot = self._app.bot
        await self._app.start()
        assert self._app.updater is not None
        await self._app.updater.start_polling(drop_pending_updates=True)
        me = await self.bot.get_me()
        logger.info("Telegram bot @%s is listening", me.username)

    async def stop(self) -> None:
        app, self._app = self._app, None
        if app is None:
            return
        if app.updater is not None and app.updater.running:
            await app.updater.stop()
        if app.running:
            await app.stop()
        await app.shutdown()

    def home_chats(self) -> list[str]:
        return self.bridge.allowlist.members(self.name) if self.bridge is not None else []

    async def on_message(self, update: Any, context: Any = None) -> None:
        bridge = self.bridge
        msg = getattr(update, "effective_message", None)
        user = getattr(update, "effective_user", None)
        if bridge is None or msg is None or user is None:
            return
        sender = str(user.id)
        name = getattr(user, "username", None) or getattr(user, "first_name", "") or ""
        if not bridge.allowed(self.name, sender):
            bridge.reject(self.name, sender, name)
            return
        audio = None
        media = getattr(msg, "voice", None) or getattr(msg, "audio", None)
        if media is not None:
            if (getattr(media, "file_size", 0) or 0) > MAX_VOICE_BYTES:
                await self.send(str(msg.chat_id), Reply("That voice note is too large."))
                return
            file = await media.get_file()
            data = bytes(await file.download_as_bytearray())
            try:
                audio = decode_voice_note(data)
            except Exception as exc:
                logger.warning("could not decode a voice note: %s", exc)
                await self.send(str(msg.chat_id), Reply("I couldn't read that audio file."))
                return
        await bridge.handle(
            IncomingMessage(
                channel=self.name,
                sender_id=sender,
                chat_id=str(msg.chat_id),
                text=getattr(msg, "text", None) or "",
                audio=audio,
                sender_name=name,
            )
        )

    async def on_callback(self, update: Any, context: Any = None) -> None:
        query = getattr(update, "callback_query", None)
        if query is None or self.bridge is None:
            return
        parsed = parse_callback(query.data)
        if parsed is None:
            await query.answer()
            return
        call_id, approved = parsed
        sender = str(query.from_user.id)
        if not self.bridge.allowed(self.name, sender):
            self.bridge.reject(self.name, sender)
            await query.answer("Not allowed.")
            return
        if self.bridge.decide(self.name, sender, call_id, approved):
            await query.answer("Approved." if approved else "Denied.")
        else:
            await query.answer("Already decided or expired.")

    async def send(self, chat_id: str, reply: Reply) -> None:
        bot = self._require_bot()
        if reply.photo is not None:
            await bot.send_photo(
                chat_id=chat_id, photo=reply.photo, caption="Screen after the task"
            )
        if reply.voice is not None:
            await bot.send_voice(chat_id=chat_id, voice=reply.voice)
        for chunk in split_text(reply.text):
            await bot.send_message(chat_id=chat_id, text=chunk)

    async def request_approval(self, request: ApprovalRequest) -> None:
        bot = self._require_bot()
        text = request.describe()[:MAX_TEXT]
        markup = approval_keyboard(request.call_id)
        prompts = self._prompts.setdefault(request.call_id, [])
        for chat_id in self.home_chats():
            try:
                sent = await bot.send_message(chat_id=chat_id, text=text, reply_markup=markup)
            except Exception as exc:
                logger.warning("could not send an approval prompt to %s: %s", chat_id, exc)
                continue
            prompts.append(_Prompt(chat_id, sent.message_id, text))

    async def approval_closed(self, call_id: str, outcome: str) -> None:
        prompts = self._prompts.pop(call_id, [])
        bot = self._require_bot() if prompts else None
        for prompt in prompts:
            try:
                await bot.edit_message_text(
                    chat_id=prompt.chat_id,
                    message_id=prompt.message_id,
                    text=f"{prompt.text}\n\n{outcome}"[:MAX_TEXT],
                )
            except Exception as exc:
                logger.info("could not update an approval prompt: %s", exc)

    def _require_bot(self) -> Any:
        if self.bot is None:
            raise RuntimeError("Telegram adapter is not started")
        return self.bot

    async def _on_error(self, update: object, context: Any) -> None:
        logger.error("Telegram handler error: %s", getattr(context, "error", None))
