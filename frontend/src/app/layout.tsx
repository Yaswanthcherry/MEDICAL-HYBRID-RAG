import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MedClarity Clinical Assistant | Telemedicine RAG Workspace",
  description:
    "Airy telemedicine bento dashboard and live streaming clinical assistant with layered anatomical health snapshot and verified citations.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans text-[#060810] antialiased">
        {children}
      </body>
    </html>
  );
}
