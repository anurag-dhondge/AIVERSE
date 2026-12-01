## Project Summary
AIVERSE is a modern, simple web application for AI-powered image intelligence. It provides high-precision image restoration, object detection, and generative AI capabilities through a clean, accessible interface.

## Tech Stack
- **Frontend**: Next.js 15+, React 19, Tailwind CSS v4, Lucide React
- **Backend**: Flask (Python), Flask-CORS
- **AI/ML**: PyTorch, Diffusers, Ultralytics (YOLOv8), OpenCV
- **Fonts**: Inter (Sans-serif)

## Architecture
- **Frontend**: Clean React dashboard in `/frontend/src/app/page.tsx`.
- **Backend**: Flask API in `app.py` handling ML processing.
- **API**: Centralized fetch utility in `lib/api.ts`.

## User Preferences
- **Aesthetic**: Simple, modern, clean lines, neutral colors with indigo accents.
- **UI**: Single-page dashboard, easy to use, "non-AI" feel.

## Project Guidelines
- **Simplicity**: Keep the UI uncluttered and intuitive.
- **Consistency**: Use standard Tailwind utilities and neutral color palettes.
- **Reliability**: Ensure robust error handling for API calls.

## Common Patterns
- **Cards**: Use standard border-based cards for sections.
- **Buttons**: Indigo primary buttons for main actions.
- **Forms**: Clean, bordered inputs and file upload areas.
