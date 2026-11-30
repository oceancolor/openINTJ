import { startServer } from "./listen.js";

startServer().catch((e) => {
  console.error("Server start failed:", e);
  process.exit(1);
});
