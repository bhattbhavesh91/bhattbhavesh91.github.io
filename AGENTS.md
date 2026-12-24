# AGENTS.md

Instructions for AI coding agents working on `bhattbhavesh91.github.io`.

## Repository Overview

- **Site:** Personal technical AI/ML blog of Bhavesh Bhatt (`https://bhattbhavesh91.github.io/`).
- **Stack:** Jekyll + Minimal Mistakes theme (vendored in `_layouts/`, `_includes/`, `_sass/`, `assets/`), hosted on GitHub Pages.
- **Default branch:** `master` (keep this in mind for any `raw.githubusercontent.com` URLs).

## Build & GitHub Pages Constraints

- GitHub Pages builds directly from `master` in `--safe` mode using the `github-pages` gem (`jekyll` ~3.10, `liquid` ~4.0).
- **Do not** add custom Ruby plugins in `_plugins/` or unwhitelisted gems to `plugins:` in `_config.yml`. Only GitHub Pages-allowlisted plugins are supported (`jekyll-paginate`, `jekyll-sitemap`, `jekyll-gist`, `jekyll-feed`, `jemoji`, `jekyll-seo-tag`).
- Local preview (when `github-pages` is installed via Bundler):
  ```bash
  bundle install
  bundle exec jekyll serve
  ```

## Key Files

- `_config.yml`: Site settings, `url`, author metadata, `include:` (`llms.txt`, `.well-known`), `exclude:`, and `plugins:`.
- `robots.txt`: Search and AI citation crawler rules + `Sitemap` directive.
- `llms.txt`: Liquid template (`layout: null`, `permalink: /llms.txt`) generating the `llms.txt` v2/v2.1 Markdown index on every build.
- `_includes/head/custom.html`: Emits `rel="describedby"`, per-post `rel="alternate" type="text/markdown"`, and `@graph` Schema.org JSON-LD (`Person`, `WebSite`, `TechArticle`).
- `_layouts/single.html` & `_includes/seo.html`: Render post layout, Open Graph tags, and `last_modified_at` / `modified` timestamps.
- `_posts/`: Blog posts (`YYYY-MM-DD-slug.md`). Avoid spaces in new filenames.
- `_pages/`: Static pages (`/about/`, `/talks/`, `/mlvideos/`, `/certifications/`, `/contact/`, etc.).

## Authoring Guidelines for New or Updated Posts

1. **Front matter:** Always include `title`, `date`, `categories`, `tags`, `description` (1–2 accurate sentences), and `last_modified_at: YYYY-MM-DD` when updating existing posts.
2. **Extraction-friendly structure:** Start with a 2–3 sentence **TL;DR** containing the problem, tools/models, and key takeaway; use descriptive `##`/`###` headings, labeled code fences, and compact tables where appropriate.
3. **JSON-LD safety:** `_includes/head/custom.html` serializes post metadata with Liquid `| jsonify`; do not remove `| jsonify` or introduce unescaped template strings inside `<script type="application/ld+json">`.
4. **Keep `README.md` and `AGENTS.md` in `exclude:`** in `_config.yml` so Jekyll does not publish them as HTML pages.
