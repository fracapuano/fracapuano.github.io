import { geoArea, geoNaturalEarth1, geoPath, type GeoPermissibleObjects } from "d3-geo";
import { select } from "d3-selection";
import "d3-transition";
import { zoom, zoomIdentity, type ZoomTransform } from "d3-zoom";
import { feature, mesh } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";
import places from "virtual:trips";

interface Region {
  c: string; // country
  n: string; // region
}

export interface TripsMap {
  destroy: () => void;
}

export const formatDate = (date: string) => {
  const [year, month, day] = date.split("-").map(Number);
  return new Date(year, (month || 1) - 1, day || 1).toLocaleDateString("en-GB", {
    year: "numeric",
    ...(month && { month: "short" }),
    ...(day && { day: "numeric" }),
  });
};

const projection = geoNaturalEarth1().scale(180).translate([500, 250]).precision(0.2);

/** Downloads the borders and turns them into shapes ready to paint. */
async function buildWorld() {
  const response = await fetch(`${import.meta.env.BASE_URL}trips-map.json`);
  if (!response.ok) throw new Error("Could not load the map");
  const topology = (await response.json()) as Topology<{ regions: GeometryCollection<Region> }>;

  const object = topology.objects.regions;
  const regions = object.geometries.map((g) => g.properties as Region);
  const shapes = feature(topology, object).features;
  // A tiny island wound the wrong way would otherwise fill the whole globe
  for (const { geometry: g } of shapes) {
    if (!g || (g.type !== "Polygon" && g.type !== "MultiPolygon")) continue;
    for (const p of g.type === "Polygon" ? [g.coordinates] : g.coordinates) {
      if (geoArea({ type: "Polygon", coordinates: p }) > 6.3) p.forEach((ring) => ring.reverse());
    }
  }

  const measure = geoPath(projection);
  const toPath = (g: GeoPermissibleObjects) => {
    const p = new Path2D();
    geoPath(projection, p as unknown as CanvasRenderingContext2D)(g);
    return p;
  };
  const collect = (keep: (i: number) => boolean) =>
    toPath({
      type: "GeometryCollection",
      geometries: shapes.filter((s, i) => s.geometry && keep(i)).map((s) => s.geometry),
    });

  const land = collect(() => true);
  const countryLines = toPath(mesh(topology, object, (a, b) => a !== b && (a.properties as Region).c !== (b.properties as Region).c));
  const regionLines = toPath(mesh(topology, object, (a, b) => a !== b && (a.properties as Region).c === (b.properties as Region).c));
  const paths = shapes.map((s) => toPath(s));
  const boxes = shapes.map((s) => measure.bounds(s));

  const spots = places.map((place) => ({ ...place, xy: projection([place.lon, place.lat]) as [number, number] }));
  const visited = new Set(spots.map((s) => s.region));
  const countries = new Set(spots.map((s) => s.country));
  const visitedCountries = collect((i) => countries.has(regions[i].c) && !visited.has(i));
  return { regions, land, countryLines, regionLines, paths, boxes, sphere: measure.bounds({ type: "Sphere" }), spots, visited, visitedCountries };
}

// Built once, then reused each time the page is opened
let cached: ReturnType<typeof buildWorld> | undefined;
const getWorld = () => {
  cached ??= buildWorld().catch((error) => {
    cached = undefined;
    throw error;
  });
  return cached;
};

// The corners of the opening view: Portugal to Greece, Sicily to Stockholm
const EUROPE = ([[-10, 35.5], [31, 35.5], [-10, 61], [31, 61]] as [number, number][]).map((p) => projection(p) as [number, number]);

/** Draws the world on a canvas, with the region around each visited city highlighted. */
export async function createTripsMap(canvas: HTMLCanvasElement, onHover: (text: string) => void): Promise<TripsMap> {
  const { regions, land, countryLines, regionLines, paths, boxes, sphere, spots, visited, visitedCountries } = await getWorld();
  const [[left, top], [right, bottom]] = sphere;
  let view: ZoomTransform = zoomIdentity;
  let width = 0;
  let height = 0;
  let hovered = -1;
  let frame = 0;
  const ctx = canvas.getContext("2d")!;
  const fit = () => Math.min(width / (right - left), height / (bottom - top)) || 1;
  const color = (name: string, alpha = 1) =>
    `hsl(${getComputedStyle(document.documentElement).getPropertyValue(name).trim()} / ${alpha})`;

  const paint = () => {
    frame = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const k = view.k;
    const zoomed = k / fit();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * view.x, dpr * view.y);
    ctx.lineJoin = "round";
    ctx.fillStyle = color("--foreground", 0.13);
    ctx.fill(land);
    ctx.fillStyle = color("--link", 0.28);
    ctx.fill(visitedCountries);
    ctx.fillStyle = color("--link", 0.75);
    visited.forEach((i) => ctx.fill(paths[i]));
    if (hovered >= 0) {
      ctx.fillStyle = color("--link", 0.3);
      ctx.fill(paths[hovered]);
    }
    ctx.strokeStyle = color("--background");
    const detail = Math.max(0, Math.min(1, (zoomed - 2) / 3));
    if (detail) {
      ctx.globalAlpha = detail * 0.7;
      ctx.lineWidth = 0.6 / k;
      ctx.stroke(regionLines);
      ctx.globalAlpha = 1;
    }
    ctx.lineWidth = (detail ? 1.4 : 0.7) / k;
    ctx.stroke(countryLines);

    // Dots, then as many city names as fit without overlapping
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const r = zoomed > 3 ? 4 : 2.5;
    const houseSize = zoomed > 3 ? 20 : 14;
    const points = spots
      .map((s) => ({ name: s.city, home: s.home, at: view.apply(s.xy) }))
      .filter(({ at: [x, y] }) => x > 0 && y > 0 && x < width && y < height)
      .sort((a, b) => +b.home - +a.home) // homes get their names first
      .map(({ name, home, at: [x, y] }) => ({ name, home, x, y, r: home ? houseSize / 2 : r }));
    const taken = points.map(({ x, y, r }) => [x - r, y - r, x + r, y + r]);
    ctx.fillStyle = color("--link");
    ctx.strokeStyle = color("--background");
    ctx.lineWidth = 1.5;
    for (const { x, y } of points.filter((p) => !p.home)) {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 7);
      ctx.fill();
      ctx.stroke();
    }
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.font = `${houseSize}px sans-serif`;
    ctx.fillStyle = color("--foreground");
    for (const { x, y } of points.filter((p) => p.home)) ctx.fillText("🏡", x, y);
    ctx.textAlign = "left";
    ctx.font = `14px ${getComputedStyle(document.body).fontFamily}`;
    ctx.lineWidth = 3.5;
    for (const { name, x, y, r } of points) {
      const w = ctx.measureText(name).width;
      // Right of the spot, then left, below and above
      for (const [tx, ty] of [[x + r + 4, y], [x - r - 4 - w, y], [x - w / 2, y + r + 9], [x - w / 2, y - r - 9]]) {
        const b = [tx - 2, ty - 8, tx + w + 2, ty + 8];
        if (b[0] < 0 || b[2] > width) continue;
        if (taken.some((o) => o[2] > b[0] && o[0] < b[2] && o[3] > b[1] && o[1] < b[3])) continue;
        taken.push(b);
        ctx.strokeText(name, tx, ty);
        ctx.fillText(name, tx, ty);
        break;
      }
    }
  };
  const draw = () => {
    if (!frame) frame = requestAnimationFrame(paint);
  };

  const behaviour = zoom<HTMLCanvasElement, unknown>()
    .clickDistance(6)
    .on("zoom", (e) => {
      view = e.transform;
      draw();
    });
  const selection = select(canvas).call(behaviour);
  const go = (t: ZoomTransform) => selection.call(behaviour.transform, t);
  const showing = (x0: number, y0: number, x1: number, y1: number) => {
    const k = Math.min(width / (x1 - x0), height / (y1 - y0));
    return zoomIdentity.translate(width / 2 - (k * (x0 + x1)) / 2, height / 2 - (k * (y0 + y1)) / 2).scale(k);
  };
  const europe = () => {
    const xs = EUROPE.map((p) => p[0]);
    const ys = EUROPE.map((p) => p[1]);
    return showing(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
  };

  const describe = (i: number) => {
    const { c, n } = regions[i];
    const here = spots.filter((s) => s.region === i).map((s) => {
      const notes = [s.home && "lived here", ...[...s.dates].sort().map(formatDate)].filter(Boolean);
      return s.city + (notes.length ? ` (${notes.join(", ")})` : "");
    });
    return (n === c ? c : `${n}, ${c}`) + (here.length ? `: ${here.join(", ")}` : "");
  };
  const hit = (e: MouseEvent) => {
    const rect = canvas.getBoundingClientRect();
    const [x, y] = view.invert([e.clientX - rect.left, e.clientY - rect.top]);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return paths.findIndex((p, i) => {
      const [[a, b], [c, d]] = boxes[i];
      return x >= a && x <= c && y >= b && y <= d && ctx.isPointInPath(p, x, y);
    });
  };
  const hover = (i: number) => {
    if (i === hovered) return;
    hovered = i;
    onHover(i >= 0 ? describe(i) : "");
    draw();
  };
  const onMove = (e: PointerEvent) => {
    if (e.pointerType === "mouse" && !e.buttons) hover(hit(e));
  };
  const onLeave = (e: PointerEvent) => {
    if (e.pointerType === "mouse") hover(-1);
  };
  const onClick = (e: MouseEvent) => hover(hit(e));
  const onKey = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const move = { ArrowLeft: [80, 0], ArrowRight: [-80, 0], ArrowUp: [0, 80], ArrowDown: [0, -80] }[e.key];
    if (move) selection.call(behaviour.translateBy, move[0] / view.k, move[1] / view.k);
    else if (e.key === "+" || e.key === "=") selection.call(behaviour.scaleBy, 1.5);
    else if (e.key === "-") selection.call(behaviour.scaleBy, 1 / 1.5);
    else return;
    e.preventDefault();
  };
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerleave", onLeave);
  canvas.addEventListener("click", onClick);
  canvas.addEventListener("keydown", onKey);

  let started = false;
  const observer = new ResizeObserver(() => {
    const before = view.invert([width / 2, height / 2]);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width) return;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    behaviour
      .extent([[0, 0], [width, height]])
      .scaleExtent([fit(), fit() * 60])
      .translateExtent([[left, top], [right, bottom]]);
    // Open on Europe; after a resize, keep the same centre and scale
    const k = Math.max(view.k, fit());
    go(started ? zoomIdentity.translate(width / 2 - k * before[0], height / 2 - k * before[1]).scale(k) : europe());
    started = true;
    paint();
  });
  observer.observe(canvas);
  document.fonts?.ready.then(draw);

  return {
    destroy: () => {
      observer.disconnect();
      selection.interrupt().on(".zoom", null);
      cancelAnimationFrame(frame);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerleave", onLeave);
      canvas.removeEventListener("click", onClick);
      canvas.removeEventListener("keydown", onKey);
    },
  };
}
