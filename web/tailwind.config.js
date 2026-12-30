/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#DDE2E8',
        paper: '#FAFBFC',
        panel: '#F1F4F6',
        panel2: '#E8ECF0',
        ink: '#0E1A26',
        ink2: '#47566A',
        ink3: '#7A8794',
        rule: '#D2D9E0',
        rule2: '#E3E8ED',
        petrol: {
          DEFAULT: '#0D5C6D',
          dark: '#093F4B',
          light: '#D5E8EB',
          xl: '#EAF3F5',
        },
        saffron: {
          DEFAULT: '#D99A00',
          dark: '#9A6B00',
          light: '#FBEBC4',
        },
        moss: {
          DEFAULT: '#2F7A4C',
          light: '#DAEBDF',
        },
        madder: {
          DEFAULT: '#B23A30',
          light: '#F6DBD7',
        },
      },
      fontFamily: {
        serif: ['"Source Serif 4"', '"Palatino Linotype"', 'Georgia', 'serif'],
        sans: ['"Source Sans 3"', '"Segoe UI"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"DejaVu Sans Mono"', 'monospace'],
      },
    },
  },
  plugins: [],
};
