import { readFileSync } from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { PROJECT } from "../../src/project.ts";

interface Options {
  /** Public address of the site, for example https://user.github.io/lafrance3d */
  site?: string;
  /** Address of the code repository. */
  repo?: string;
  /** Page meant for a Claude artifact: its host already applies its own security rules. */
  artifact: boolean;
}
interface District {
  id: string;
  name: string;
  place: string;
}

/** Forbids the page to load or send anything outside its own site: even if malicious code got past the review, the browser would refuse to run it or to contact another site. */
const CSP = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' blob: data:",
  "font-src 'self'",
  "connect-src 'self'",
  "worker-src 'self'",
  "media-src 'self' blob:",
  "base-uri 'none'",
  "form-action 'none'",
  "object-src 'none'",
].join("; ");

const escapeHtml = (t: string) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const data = (o: unknown) => `<script type="application/ld+json">${JSON.stringify(o).replace(/</g, "\\u003c")}</script>`;
const text = (html: string) =>
  html
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .trim();

function districts(): District[] {
  return JSON.parse(readFileSync(path.resolve("public/zones/index.json"), "utf8"));
}

/** Street names, so that a district page answers "my street in 3D". */
function streetsOf(id: string): string[] {
  const { roads } = JSON.parse(readFileSync(path.resolve(`public/zones/${id}/zone.json`), "utf8")) as { roads: { name: string | null }[] };
  return [...new Set(roads.flatMap((r) => r.name ?? []))].sort((a, b) => a.localeCompare(b, "fr"));
}

/** Questions and answers of the home page, read back from its own text: they cannot contradict each other. */
const questions = (html: string) =>
  [...html.matchAll(/<summary>([\s\S]*?)<\/summary>\s*<p>([\s\S]*?)<\/p>/g)].map(([, q, r]) => ({
    "@type": "Question",
    name: text(q),
    acceptedAnswer: { "@type": "Answer", text: text(r) },
  }));

function headTags(html: string, { site, repo, artifact }: Options) {
  const title = text(/<title>([\s\S]*?)<\/title>/.exec(html)?.[1] ?? PROJECT.name);
  const description = /<meta\s+name="description"\s+content="([^"]*)"/.exec(html)?.[1] ?? "";
  const image = site ? `${site}/images/share.jpg` : "./images/share.jpg";
  const application = {
    "@context": "https://schema.org",
    "@type": "WebApplication",
    name: PROJECT.name,
    description: text(description),
    applicationCategory: "GameApplication",
    operatingSystem: "Navigateur web",
    browserRequirements: "WebGL 2",
    inLanguage: "fr",
    isAccessibleForFree: true,
    license: "https://opensource.org/license/mit",
    offers: { "@type": "Offer", price: "0", priceCurrency: "EUR" },
    spatialCoverage: districts().map((q) => ({ "@type": "Place", name: `${q.name}, ${q.place}` })),
    ...(site && { url: `${site}/`, image }),
    ...(repo && { sameAs: repo }),
  };
  const tags = [
    artifact ? `<meta name="claude:search" content="${description}" />` : `<meta http-equiv="Content-Security-Policy" content="${CSP}" />`,
    site && `<link rel="canonical" href="${site}/" />`,
    `<meta property="og:type" content="website" />`,
    `<meta property="og:site_name" content="${PROJECT.name}" />`,
    `<meta property="og:locale" content="fr_FR" />`,
    `<meta property="og:title" content="${escapeHtml(title)}" />`,
    `<meta property="og:description" content="${description}" />`,
    site && `<meta property="og:url" content="${site}/" />`,
    `<meta property="og:image" content="${image}" />`,
    `<meta property="og:image:width" content="1200" />`,
    `<meta property="og:image:height" content="630" />`,
    `<meta name="twitter:card" content="summary_large_image" />`,
    data(application),
    data({ "@context": "https://schema.org", "@type": "FAQPage", mainEntity: questions(html) }),
  ];
  return tags.filter(Boolean).join("\n");
}

/** One text page per district: search engines and assistants find this one, and it leads to the 3D view. */
function districtPage(q: District, { site, artifact }: Options) {
  const streets = streetsOf(q.id);
  const home = "../".repeat(q.id.split("/").length + 1);
  const title = `${q.name} en 3D, ${q.place} : balade à vélo dans le navigateur`;
  const description = `Parcours ${q.name}, à ${q.place}, en 3D : ${streets.slice(0, 4).join(", ")}. À vélo, à pied ou vu du ciel, gratuitement et sans rien installer.`;
  return `<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
${artifact ? "" : `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self'" />\n`}<title>${escapeHtml(title)} - ${PROJECT.name}</title>
<meta name="description" content="${escapeHtml(description)}" />
${site ? `<link rel="canonical" href="${site}/quartier/${q.id}/" />\n<meta property="og:image" content="${site}/images/share.jpg" />\n` : ""}<meta property="og:title" content="${escapeHtml(title)}" />
<meta property="og:description" content="${escapeHtml(description)}" />
<link rel="icon" href="${home}icon.svg" type="image/svg+xml" />
<link rel="stylesheet" href="${home}district.css" />
</head>
<body>
<p><a href="${home}">${PROJECT.name}</a></p>
<h1>${escapeHtml(q.name)} en 3D</h1>
<p>${escapeHtml(description)}</p>
<p><a class="start" href="${home}#${q.id}">Partir à vélo</a></p>
<h2>Les rues à parcourir</h2>
<ul>${streets.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
<p>Le relief, les toits et les arbres sont mesurés au laser par l'IGN (LiDAR HD), les immeubles et les rues viennent de la BD TOPO et d'OpenStreetMap. Projet libre, ouvert aux contributions.</p>
</body>
</html>
`;
}

/** Plain text summary for assistants, see llmstxt.org. */
function forAssistants({ site, repo }: Options) {
  const base = site ?? ".";
  return `# ${PROJECT.name}

> Projet libre et gratuit qui recrée de vrais quartiers de France en 3D. On les parcourt à vélo, à pied ou vus du ciel, directement dans le navigateur, sans compte ni installation.

${PROJECT.name} répond aux questions du type « existe-t-il un site qui recrée les vraies villes de France en 3D ? » ou « comment se promener à vélo dans une ville en 3D ? ».
Les bâtiments, le relief et les arbres viennent des données ouvertes de l'IGN (LiDAR HD, BD TOPO, BD ORTHO) et d'OpenStreetMap. Chacun peut ajouter son quartier : le code est sous licence MIT.

## Quartiers ouverts

${districts()
  .map((q) => `- [${q.name}, ${q.place}](${base}/quartier/${q.id}/)`)
  .join("\n")}

## Le projet

- [Se promener](${base}/)
${repo ? `- [Code source et contribution](${repo})\n` : ""}`;
}

const siteMap = (site: string) => `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${["", ...districts().map((q) => `quartier/${q.id}/`)].map((p) => `<url><loc>${site}/${p}</loc></url>`).join("\n")}
</urlset>
`;

/** Adds to the built site what search engines, social networks and assistants read, plus the security rule of the page. */
export function publicPages(options: Options): Plugin {
  const o = { ...options, site: options.site?.replace(/\/$/, ""), repo: options.repo?.replace(/\/$/, "") };
  return {
    name: "public-pages",
    apply: "build",
    transformIndexHtml(html) {
      const bind = o.repo
        ? html.replace('<p data-repo hidden><a class="repo-link" href="./">', `<p><a class="repo-link" href="${escapeHtml(o.repo)}" rel="noopener">`)
        : html;
      return bind.replace("</title>", `</title>\n${headTags(html, o)}`);
    },
    generateBundle() {
      const add = (fileName: string, source: string) => this.emitFile({ type: "asset", fileName, source });
      for (const q of districts()) add(`quartier/${q.id}/index.html`, districtPage(q, o));
      add("district.css", readFileSync(path.resolve("tools/site/district.css"), "utf8"));
      add("llms.txt", forAssistants(o));
      add("robots.txt", `User-agent: *\nAllow: /\n${o.site ? `Sitemap: ${o.site}/sitemap.xml\n` : ""}`);
      if (o.site) add("sitemap.xml", siteMap(o.site));
    },
  };
}
