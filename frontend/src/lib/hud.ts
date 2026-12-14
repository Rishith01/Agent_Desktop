import { isTauri } from "./config";

async function hudWindow() {
  if (!isTauri()) return null;
  const { WebviewWindow } = await import("@tauri-apps/api/webviewWindow");
  return WebviewWindow.getByLabel("hud");
}

export async function setHudVisible(visible: boolean): Promise<boolean> {
  const hud = await hudWindow();
  if (!hud) return false;
  if (visible) {
    await hud.show();
    await hud.setAlwaysOnTop(true);
  } else {
    await hud.hide();
  }
  return visible;
}

export async function hudVisible(): Promise<boolean> {
  const hud = await hudWindow();
  return hud ? hud.isVisible() : false;
}
