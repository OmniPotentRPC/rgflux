const MARKDOWN_ROUTES = new Map([
  ["/", "/llms.txt"],
  ["/index.html", "/llms.txt"],
]);

const DISCOVERY_LINK_HEADER = [
  "</llms.txt>; rel=\"alternate\"; type=\"text/markdown\"",
  "</llms-full.txt>; rel=\"alternate\"; type=\"text/markdown\"",
  "</.well-known/agent-skills/index.json>; rel=\"service-doc\"; type=\"application/json\"",
  "</sitemap.xml>; rel=\"sitemap\"; type=\"application/xml\"",
].join(', ');

const NO_VARY_SEARCH = "params=(\"utm_source\" \"utm_medium\" \"utm_campaign\" \"utm_term\" \"utm_content\" \"gclid\" \"fbclid\")";
const CONTENT_SIGNAL = "ai-train=yes, search=yes, ai-input=yes";

function prefersMarkdown(acceptHeader) {
  if (!acceptHeader) return false;
  let mdQ = -1;
  let htmlQ = -1;
  for (const part of acceptHeader.split(',')) {
    const pieces = part.trim().split(';');
    const media = (pieces[0] || '').trim().toLowerCase();
    let q = 1.0;
    for (let i = 1; i < pieces.length; i++) {
      const m = pieces[i].trim().match(/^q=([0-9.]+)$/i);
      if (m) {
        const parsed = Number.parseFloat(m[1]);
        if (!Number.isNaN(parsed)) q = parsed;
      }
    }
    if (media === 'text/markdown') mdQ = Math.max(mdQ, q);
    if (media === 'text/html' || media === 'application/xhtml+xml') htmlQ = Math.max(htmlQ, q);
  }
  return mdQ > 0 && mdQ >= htmlQ;
}

export async function onRequest(context) {
  const { request, env, next } = context;
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    return next();
  }

  const url = new URL(request.url);

  if (url.pathname.startsWith('/.well-known/')) {
    const assetResp = await env.ASSETS.fetch(request);
    if (assetResp.status === 304) {
      return assetResp;
    }
    const ct = (assetResp.headers.get('Content-Type') || '').toLowerCase();
    if (assetResp.status === 404 || (assetResp.ok && ct.includes('text/html'))) {
      return new Response('Not Found\n', {
        status: 404,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'Cache-Control': 'no-store',
          'Cross-Origin-Resource-Policy': 'same-site',
        },
      });
    }
    if (!assetResp.ok) {
      return assetResp;
    }
    const headers = new Headers(assetResp.headers);
    if (url.pathname.endsWith('.json')) {
      headers.set('Content-Type', 'application/json; charset=utf-8');
    } else if (url.pathname.endsWith('.md')) {
      headers.set('Content-Type', 'text/markdown; charset=utf-8');
    } else if (url.pathname.endsWith('.txt')) {
      headers.set('Content-Type', 'text/plain; charset=utf-8');
    }
    headers.set('Access-Control-Allow-Origin', '*');
    headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(request.method === 'HEAD' ? null : assetResp.body, {
      status: assetResp.status,
      headers,
    });
  }

  const mdPath = MARKDOWN_ROUTES.get(url.pathname);
  if (!mdPath || !prefersMarkdown(request.headers.get('Accept') || '')) {
    return next();
  }

  const mdUrl = new URL(mdPath, url.origin);
  const assetResp = await env.ASSETS.fetch(new Request(mdUrl.toString(), {
    method: 'GET',
    headers: { Accept: 'text/markdown, text/plain, */*' },
  }));
  if (!assetResp.ok) {
    return next();
  }

  const text = await assetResp.text();
  const tokens = Math.max(1, Math.ceil(text.length / 4));
  const headers = new Headers(assetResp.headers);
  headers.set('Content-Type', 'text/markdown; charset=utf-8');
  headers.set('Vary', 'Accept');
  headers.set('x-markdown-tokens', String(tokens));
  headers.set('Content-Signal', CONTENT_SIGNAL);
  headers.set('Cross-Origin-Resource-Policy', 'same-site');
  headers.set('No-Vary-Search', NO_VARY_SEARCH);
  headers.set('Access-Control-Allow-Origin', '*');
  headers.set('Link', DISCOVERY_LINK_HEADER);
  return new Response(request.method === 'HEAD' ? null : text, {
    status: assetResp.status,
    headers,
  });
}
