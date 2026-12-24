/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        forest: "#26382A",
        "forest-deep": "#1A1B17",
        moss: "#5C6B2F",
        sage: "#E5E5D8",
        "sage-border": "#D3D2C7",
        ivory: "#EFEFE6",
        amber: "#B98A42",
        "amber-soft": "#F3EBDD",
        ink: "#111210",
        "ink-muted": "#65665F",
        rust: "#A24535",
        "rust-soft": "#FBECE9",
      },
      fontFamily: {
        serif: ["Instrument Serif", "Iowan Old Style", "Georgia", "serif"],
        mono: ["DM Mono", "ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
        sans: [
          "Segoe UI",
          "Inter",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
      },
      boxShadow: {
        card: "0 1px 2px rgba(23, 61, 49, 0.04), 0 8px 24px -12px rgba(23, 61, 49, 0.10)",
        "card-hover": "0 4px 10px rgba(23, 61, 49, 0.06), 0 16px 32px -12px rgba(23, 61, 49, 0.14)",
      },
    },
  },
  plugins: [],
};
