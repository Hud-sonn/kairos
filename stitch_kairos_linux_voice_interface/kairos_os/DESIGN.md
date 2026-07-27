---
name: Kairos OS
colors:
  surface: '#141316'
  surface-dim: '#141316'
  surface-bright: '#3a383c'
  surface-container-lowest: '#0f0e11'
  surface-container-low: '#1c1b1f'
  surface-container: '#211f23'
  surface-container-high: '#2b292d'
  surface-container-highest: '#363438'
  on-surface: '#e6e1e6'
  on-surface-variant: '#d0c5b4'
  inverse-surface: '#e6e1e6'
  inverse-on-surface: '#323033'
  outline: '#999080'
  outline-variant: '#4d4639'
  surface-tint: '#e5c276'
  primary: '#e5c276'
  on-primary: '#3f2e00'
  primary-container: '#c4a35a'
  on-primary-container: '#4e3900'
  inverse-primary: '#755b18'
  secondary: '#e6c278'
  on-secondary: '#402d00'
  secondary-container: '#5e4505'
  on-secondary-container: '#d7b46c'
  tertiary: '#cdc5bb'
  on-tertiary: '#343029'
  tertiary-container: '#ada69c'
  on-tertiary-container: '#403c34'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#ffdf9c'
  primary-fixed-dim: '#e5c276'
  on-primary-fixed: '#251a00'
  on-primary-fixed-variant: '#5b4300'
  secondary-fixed: '#ffdea0'
  secondary-fixed-dim: '#e6c278'
  on-secondary-fixed: '#261a00'
  on-secondary-fixed-variant: '#5b4303'
  tertiary-fixed: '#e9e1d6'
  tertiary-fixed-dim: '#cdc5bb'
  on-tertiary-fixed: '#1e1b15'
  on-tertiary-fixed-variant: '#4b463e'
  background: '#141316'
  on-background: '#e6e1e6'
  surface-variant: '#363438'
typography:
  display-lg:
    fontFamily: Space Grotesk
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 52px
    letterSpacing: -0.02em
  display-lg-mobile:
    fontFamily: Space Grotesk
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 36px
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 24px
    fontWeight: '500'
    lineHeight: 32px
  body-lg:
    fontFamily: Space Grotesk
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-sm:
    fontFamily: Space Grotesk
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.05em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 14px
    letterSpacing: 0.03em
rounded:
  sm: 0.5rem
  DEFAULT: 1rem
  md: 1.5rem
  lg: 2rem
  xl: 3rem
  full: 9999px
spacing:
  unit: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 40px
  panel-width: 380px
  dock-height: 64px
---

## Brand & Style

The design system is engineered for an ambient, OS-level voice interface that balances high-tech competence with a warm, humanistic undertone. The personality is "Quietly Superior"—always present but never intrusive, responding with precision and a calm, authoritative aesthetic.

The visual style is a refined execution of **Glassmorphism**, specifically optimized for dark environments. It utilizes deep, near-black substrates with ultra-thin semi-transparent overlays to create a sense of physical layering within the screen. The interaction model emphasizes "the intelligence in the periphery," using high-contrast typography and glowing amber accents to ensure legibility and status awareness at a glance. The emotional response is one of trust and focus, removing the clutter of traditional OS interfaces in favor of a cinematic, utility-focused experience.

## Colors

The palette is rooted in a "Nocturnal" theme, prioritizing eye comfort and OLED efficiency. 

- **The Base (#08070a)**: An infinite void that serves as the canvas for all glass elements.
- **The Accents (Amber-Gold & Amber-Bright)**: Used exclusively for the assistant's state. The primary amber signifies readiness and intelligence, while the brighter variant is reserved for active speech and high-priority feedback.
- **The Bone Text (#e8e0d5)**: A warm off-white that reduces harsh contrast, making long-form assistant responses easier to read against dark backgrounds.
- **The Surfaces**: Layered glass values. The primary surface is for standard containers, while the secondary surface is for interactive elements like buttons or hover states.

## Typography

This design system employs a dual-font strategy to distinguish between content and system data. 

**Space Grotesk** is used for all primary UI and display text. Its geometric quirks provide a futuristic, architectural feel that aligns with the OS-level nature of the product. 

**JetBrains Mono** is utilized for all system metadata, timestamps, status labels, and "machine-logic" outputs. This monospaced font reinforces the "competent assistant" persona, suggesting technical precision. 

- Use **Uppercase + Letter Spacing** for labels to increase scan-speed.
- All body text should use the Bone (#e8e0d5) color, while secondary metadata should use Grey (#8a8681).

## Layout & Spacing

The layout is built on a **4px modular grid**. As a voice assistant, the system relies on **Contextual Floating Panels** rather than a traditional full-screen grid.

- **Docked State**: The assistant lives in a pill-shaped bar at the bottom center or top corner of the screen.
- **Active Panels**: These dock to the right side of the screen (on desktop/tablet) or expand from the bottom (on mobile). Panels should never exceed a 380px width to ensure they don't occlude the underlying OS content entirely.
- **Margins**: A minimum 24px "safe zone" from the edge of the display is required for all floating elements to maintain the "floating glass" illusion.

## Elevation & Depth

Depth is conveyed through **Backdrop Blurs** and **Inner Glows** rather than drop shadows.

- **Primary Glass**: 60% opacity of #131117 with a 20px backdrop blur.
- **Surface Borders**: Every container must have a 1px solid border at 15% opacity of the Bone color (#e8e0d5) to define its edge against the dark background.
- **Speaking State Elevation**: When the assistant is active, the container gains a 2px inner-border (stroke) of the Speaking Accent (#e0bc73) and a subtle 40px outer bloom (glow) of the same color at 10% opacity.
- **Stacking**: Z-index is used to stack "Toasts" above "Panels," with toasts having a higher blur radius (40px) to indicate their temporary nature.

## Shapes

The shape language is strictly **Pill-Shaped**. This geometry is chosen to contrast against the typically rectangular windows of an underlying OS, making the assistant instantly recognizable.

- **Buttons & Input Bars**: Use a full corner radius (Pill).
- **Panels**: Use a Large (rounded-xl) radius on the corners facing the center of the screen, while corners touching the bezel can remain sharp or slightly rounded (0.5rem).
- **Icons**: Should be enclosed in circular containers when used as primary actions.

## Components

### Buttons & Chips
Primary actions use the Pill shape with a semi-transparent glass fill. The text is rendered in JetBrains Mono. Hover states increase the glass opacity from 60% to 80%.

### Speaking Bar
The core component of the system. A compact pill-shaped bar that expands horizontally as the user speaks. It features a pulsating glow using the Speaking Accent (#e0bc73).

### Permission Toasts
Floating alerts that appear near the top of the display. They must feature a distinct 1px solid Amber-gold (#c4a35a) border to indicate the system is requesting access or requires attention.

### Lists & Transcription
Voice-to-text results are displayed in a vertical list. Each line of transcription uses Space Grotesk, with "historical" text fading to Tertiary Grey (#4a4844) and the "active" word appearing in Amber-bright (#e0bc73).

### Input Fields
Inputs are minimal glass bars. The caret is a 2px wide block in Amber-gold, blinking with a sharp (no-fade) transition to match the monospaced font aesthetic.