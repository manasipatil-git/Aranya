/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        forest: "#173D31",
        "forest-deep": "#0F2921",
        moss: "#315C46",
        sage: "#E8EFE4",
        "sage-border": "#CFD9CB",
        ivory: "#F7F5EF",
        amber: "#D3A34A",
        "amber-soft": "#FBF3E1",
        ink: "#18241E",
        "ink-muted": "#4C5E54",
        rust: "#A24535",
        "rust-soft": "#FBECE9",
      },
      fontFamily: {
        serif: [
          "Iowan Old Style",
          "Palatino Linotype",
          "Book Antiqua",
          "Georgia",
          "Cambria",
          "Times New Roman",
          "serif",
        ],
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
