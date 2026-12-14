import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { FloatingHUD } from "./components/FloatingHUD";
import "./index.css";

const isHud = window.location.hash === "#hud";
if (isHud) document.body.classList.add("hud");

createRoot(document.getElementById("root")!).render(<StrictMode>{isHud ? <FloatingHUD /> : <App />}</StrictMode>);
