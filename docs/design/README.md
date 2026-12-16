# Design: Safe Trail KG

**Figma prototypes:**
- [Safe Trail Platform](https://www.figma.com/make/0SH27ACHDfSMKq50EuoOqi/Safe-Trail-Platform?t=0Ce2NMDdkjoYNJ7d-1)
- [Hiking Safety App](https://www.figma.com/make/WAgbx2SGEAeQjN2MDWdCgl/Hiking-Safety-App?t=0Ce2NMDdkjoYNJ7d-1)

The working app (https://safetrail-kg.onrender.com) is built from this design. It is a mobile-first web app that also runs inside Telegram as a Mini App.

## Design goals

- **Calm, not scary.** The app talks about danger, so the look is quiet: mountain green, warm light background, one bright orange accent for actions.
- **Risk at a glance.** The risk level is shown three ways at once: color, word (Low / Moderate / High) and a segmented bar, so it reads well in bright sun and for color-blind users.
- **One action per screen.** Each screen has one main button: Check risk → What to take → Leave a plan.
- **Help is always one tap away.** 112 rescue connection is visible on every screen.
- **Three languages.** Russian, Kyrgyz, English: layouts leave room for longer Kyrgyz words.

## Colors

| Role | HEX |
|---|---|
| Primary (mountain green) | `#1C3A2C` |
| Accent (actions, SOS) | `#F26B1D` |
| Background | `#F5F4EF` |
| Text | `#16271E` |
| Secondary text | `#6B7570` |
| Risk: low | `#4BA672` on `#E6F4EC` |
| Risk: moderate | `#E2AC2A` on `#FDF6E3` |
| Risk: high | `#D25A42` on `#FBE9E5` |

## Typography

**Inter**: headings 700–800, body 400–500. Large numbers (distance, elevation gain, time) in bold so they can be read quickly on a phone.

## Figma mockups

These are design concepts: names, numbers and weather on them are example data. The live app shows real data.

| Home | Live conditions | Routes |
|---|---|---|
| ![Home](figma-01-home.jpg) | ![Live conditions](figma-02-live-conditions.jpg) | ![Routes](figma-03-routes.jpg) |

| Route card | Risk level | Risk details |
|---|---|---|
| ![Route card](figma-04-route-card.jpg) | ![Risk](figma-05-risk.jpg) | ![Risk details](figma-06-risk-details.jpg) |

| Recommendations | Gear checklist | Return timer |
|---|---|---|
| ![Recommendations](figma-07-recommendations.jpg) | ![Checklist](figma-08-checklist.jpg) | ![Return timer](figma-09-return-timer.jpg) |

## From design to the MVP

| In the design | In the working app |
|---|---|
| Segmented risk bar Low / Moderate / High | ✅ Risk screen, level from the ML model + rules |
| Safety recommendations «for today» | ✅ Latest start time, turn-back time, reasons |
| Smart gear checklist with progress | ✅ Checklist built for today's weather, with % packed |
| Return timer + emergency contact | ✅ Return timer; family gets a **Telegram** alert (SMS is on the roadmap) |
| Popular routes with difficulty filter | ✅ 4 ready routes + any custom route on the map |
| Elevation profile, offline PDF report | 🔜 Roadmap |

## Designer

[@jn1661](https://github.com/jn1661)
