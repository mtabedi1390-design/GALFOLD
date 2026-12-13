# GALFOLD research website

A domain-agnostic, static research website for GALFOLD.

## Structure

- `index.html` — semantic content and page structure
- `styles.css` — responsive visual system
- `script.js` — accessible mobile navigation
- `../assets/galfold-hero.svg` and `../assets/galfold-inference-concept.gif` — existing repository visuals

## Local preview

From the repository root, serve the repository over HTTP so relative asset paths resolve:

```bash
python -m http.server 8000
```

Open `http://localhost:8000/website/`.

## Deployment

The website is designed to deploy as a static artifact through GitHub Pages Actions. No domain is hard-coded. Configure the repository's Pages source to **GitHub Actions**, then the workflow in `.github/workflows/pages-website.yml` can publish the contents of this directory.

## Scientific-content policy

The website distinguishes implemented software foundations, historical audited values, planned work, and unverified milestones. It does not claim that a trained end-to-end 2D-to-3D model or real-observation validation exists. Update scientific statements only against repository evidence and reproducible outputs.

External fonts are loaded from Google Fonts; the page remains readable using local system fallbacks if they are unavailable.
