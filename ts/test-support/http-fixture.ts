import { once } from "node:events";
import { createServer } from "node:http";

/** Exercise the real HTTP client without depending on public DNS or an external site. */
export const withHttpFixture = async <T>(request: (url: string) => Promise<T>): Promise<T> => {
  const server = createServer((req, res) => {
    const matched = req.method === "GET" && req.url === "/example";
    res.writeHead(matched ? 200 : 404, { "Content-Type": "text/plain", Connection: "close" });
    res.end(matched ? "example response" : "unexpected request");
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try {
    const address = server.address();
    if (!address || typeof address === "string") throw new Error("Missing HTTP fixture address");
    return await request(`http://127.0.0.1:${address.port}/example`);
  } finally {
    await new Promise<void>((resolve, reject) => {
      server.close((error) => (error ? reject(error) : resolve()));
      server.closeAllConnections();
    });
  }
};
