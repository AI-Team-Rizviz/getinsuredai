/** @type {import('next').NextConfig} */
const API_GATEWAY_INTERNAL_URL = (process.env.API_GATEWAY_INTERNAL_URL || "http://api-gateway:8000").replace(/\/+$/, "");

const nextConfig = {
  output: "standalone",
  optimizeFonts: false,
  async rewrites() {
    return [
      {
        source: "/api-proxy/:path*",
        destination: `${API_GATEWAY_INTERNAL_URL}/:path*`,
      },
    ];
  },
  async headers() {
    // The apps that host the Copilot window: the portal, the underwriting workbench and the Claims Manager's app.
    const parents = [process.env.NEXT_PUBLIC_PORTAL_URL || "http://localhost:3000", process.env.NEXT_PUBLIC_UNDERWRITING_URL || "http://localhost:3005",
                     process.env.NEXT_PUBLIC_CLAIMS_URL || "http://localhost:3011"]
      .map(value => new URL(value).origin).join(" ");
    return [{source: "/embed", headers: [{key: "Content-Security-Policy", value: `frame-ancestors 'self' ${parents}`}]}];
  },
  // Lets client code tell demo from prod (see lib/envMode.ts).
  env: { NEXT_PUBLIC_ENV_VAR: process.env.ENV_VAR || "" },
};

export default nextConfig;
