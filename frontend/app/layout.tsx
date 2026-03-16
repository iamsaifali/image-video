import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Room Motion Studio",
  description:
    "Upload a room image, track the Kling video generation job, and preview the finished motion clip in one place.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
