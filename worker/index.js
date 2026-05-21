/**
 * RetailNova Cloudflare Worker
 * Routes:
 *   GET  /api/products?limit=24&cat=all
 *   POST /api/submit          { session_id, product_id, liked }
 *   POST /api/recommend       { session_id, liked_ids: [id, id, id] }
 *   GET  /api/feed?limit=12
 *   GET  /api/trending?limit=6
 */

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS },
  });
}

function err(msg, status = 400) {
  return json({ error: msg }, status);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, { headers: CORS });
    }

    try {
      if (url.pathname === "/api/products" && request.method === "GET") {
        return handleProducts(url, env);
      }
      if (url.pathname === "/api/submit" && request.method === "POST") {
        return handleSubmit(request, env);
      }
      if (url.pathname === "/api/recommend" && request.method === "POST") {
        return handleRecommend(request, env);
      }
      if (url.pathname === "/api/feed" && request.method === "GET") {
        return handleFeed(url, env);
      }
      if (url.pathname === "/api/trending" && request.method === "GET") {
        return handleTrending(url, env);
      }
      return json({ error: "Not found" }, 404);
    } catch (e) {
      return json({ error: e.message }, 500);
    }
  },
};

/* ----------------------------------------------------------------
   GET /api/products?limit=24&cat=all|women|men
   Returns a random selection of items for the storefront grid.
---------------------------------------------------------------- */
const EXCLUDED_TYPES = [
  "Bra", "Underwear bottom", "Underwear Tights", "Underwear body",
  "Bikini top", "Swimwear bottom", "Swimsuit", "Bodysuit",
];

async function handleProducts(url, env) {
  const limit = Math.min(parseInt(url.searchParams.get("limit") || "24"), 48);
  const cat = url.searchParams.get("cat") || "all";

  const exclusions = EXCLUDED_TYPES.map(() => "?").join(",");
  let query = `SELECT item_id, name, product_type, group_name, colour, image_url
               FROM items WHERE product_type NOT IN (${exclusions})`;
  const params = [...EXCLUDED_TYPES];

  if (cat !== "all") {
    const groupMap = {
      women: "Ladieswear",
      men:   "Menswear",
      young: "Divided",
    };
    const group = groupMap[cat.toLowerCase()];
    if (group) {
      query += " AND group_name = ?";
      params.push(group);
    }
  }

  query += ` ORDER BY RANDOM() LIMIT ?`;
  params.push(limit);

  const result = await env.DB.prepare(query).bind(...params).all();
  return json({ products: result.results });
}

/* ----------------------------------------------------------------
   POST /api/submit
   Body: { session_id, product_id, liked: true|false }
   Records a like/skip in the submissions table.
---------------------------------------------------------------- */
async function handleSubmit(request, env) {
  const body = await request.json();
  const { session_id, product_id, liked } = body;
  if (!session_id || !product_id) return err("Missing session_id or product_id");

  await env.DB.prepare(
    `INSERT INTO submissions (session_id, item_id, liked, created_at)
     VALUES (?, ?, ?, datetime('now'))`
  ).bind(session_id, product_id, liked ? 1 : 0).run();

  return json({ ok: true });
}

/* ----------------------------------------------------------------
   POST /api/recommend
   Body: { session_id, liked_ids: [id, id, id] }
   Returns top 3 items by averaged similarity to all liked items.
---------------------------------------------------------------- */
async function handleRecommend(request, env) {
  const body = await request.json();
  const { session_id, liked_ids } = body;
  if (!liked_ids || liked_ids.length === 0) return err("No liked_ids provided");

  // For each liked item, fetch its top-20 neighbours with scores.
  // Average the scores across all liked items, return top 3 not in liked_ids.
  const placeholders = liked_ids.map(() => "?").join(",");
  const rows = await env.DB.prepare(
    `SELECT s.item_id as seed, s.neighbour_id, s.score
     FROM similarities s
     WHERE s.item_id IN (${placeholders})
     ORDER BY s.item_id, s.rank`
  ).bind(...liked_ids).all();

  // Accumulate scores
  const scores = {};
  for (const row of rows.results) {
    if (liked_ids.includes(row.neighbour_id)) continue; // skip already-liked
    scores[row.neighbour_id] = (scores[row.neighbour_id] || 0) + row.score;
  }

  // Sort by score, take top 3
  const topIds = Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([id]) => id);

  if (topIds.length === 0) return json({ picks: [] });

  const ph2 = topIds.map(() => "?").join(",");
  const items = await env.DB.prepare(
    `SELECT item_id, name, product_type, group_name, colour, description, image_url
     FROM items WHERE item_id IN (${ph2})`
  ).bind(...topIds).all();

  // Preserve ranking order from topIds
  const itemMap = Object.fromEntries(items.results.map(i => [i.item_id, i]));
  const picks = topIds.map(id => itemMap[id]).filter(Boolean);

  // Record the recommendation in submissions for dashboard tracking
  if (session_id) {
    for (const pick of picks) {
      await env.DB.prepare(
        `INSERT INTO submissions (session_id, item_id, liked, created_at)
         VALUES (?, ?, 2, datetime('now'))`  // liked=2 means "recommended"
      ).bind(session_id, pick.item_id).run();
    }
  }

  return json({ picks });
}

/* ----------------------------------------------------------------
   GET /api/feed?limit=12
   Returns recent likes for the dashboard live feed.
---------------------------------------------------------------- */
async function handleFeed(url, env) {
  const limit = Math.min(parseInt(url.searchParams.get("limit") || "12"), 30);

  const exclusions = EXCLUDED_TYPES.map(() => "?").join(",");
  const result = await env.DB.prepare(
    `SELECT s.session_id, s.item_id, s.created_at,
            i.name, i.product_type, i.group_name, i.colour, i.image_url
     FROM submissions s
     JOIN items i ON i.item_id = s.item_id
     WHERE s.liked = 1
       AND i.product_type NOT IN (${exclusions})
     ORDER BY s.id DESC
     LIMIT ?`
  ).bind(...EXCLUDED_TYPES, limit).all();

  return json({ feed: result.results });
}

/* ----------------------------------------------------------------
   GET /api/trending?limit=6
   Returns the most-liked items in the last 2 hours.
---------------------------------------------------------------- */
async function handleTrending(url, env) {
  const limit = Math.min(parseInt(url.searchParams.get("limit") || "6"), 12);

  const exclusions = EXCLUDED_TYPES.map(() => "?").join(",");
  const result = await env.DB.prepare(
    `SELECT i.item_id, i.name, i.product_type, i.group_name, i.colour, i.image_url,
            COUNT(*) as like_count
     FROM submissions s
     JOIN items i ON i.item_id = s.item_id
     WHERE s.liked = 1
       AND s.created_at >= datetime('now', '-2 hours')
       AND i.product_type NOT IN (${exclusions})
     GROUP BY i.item_id
     ORDER BY like_count DESC
     LIMIT ?`
  ).bind(...EXCLUDED_TYPES, limit).all();

  return json({ trending: result.results });
}
