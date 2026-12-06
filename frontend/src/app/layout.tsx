import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fairfield Wildlife Surveillance v2",
  description:
    "Automated wildlife detection, ByteTrack deduplication, and human-in-the-loop verification dashboard for Fairfield, IA.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#090d16] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
