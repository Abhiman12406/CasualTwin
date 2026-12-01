import type { Metadata } from "next";
import { IBM_Plex_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const ibmPlexSans = IBM_Plex_Sans({
  variable: "--font-sans",
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
  weight: ["400", "500"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "CausalTwin — Causal Digital Twin Command Center",
  description:
    "Full-stack Causal Digital Twin platform for dynamic DAG discovery, Pearl do-calculus interventions, minimal actionable recourse, and automated refutation audits.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${ibmPlexSans.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
    >
      <body className="min-h-full bg-[#141415] text-[#EDEDED] font-sans flex flex-col selection:bg-[#38BDF8]/20 selection:text-[#EDEDED]">
        {children}
      </body>
    </html>
  );
}
