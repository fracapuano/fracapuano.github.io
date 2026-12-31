import fs from "node:fs";
import path from "node:path";
import { csvParse } from "d3-dsv";
import { geoArea, geoContains, geoDistance } from "d3-geo";
import { feature } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";
import type { Plugin } from "vite";

// Looks up the coordinates and region of every city in src/data/trips.csv while the site builds,
// so visitors don't have to download the list of all cities.
//
// To add a trip, add a line to trips.csv: country,city,date,home,lat,lon
// - date: 2025-05-03, 2025-05, 2025 or empty
// - home: "yes" for a city you have lived in, otherwise empty
// - for the smaller of two cities with the same name in one country, add its region and quote it:
//   United States,"Portland, Maine",2025-05-03,,,
// - lat and lon: only for a place too small for the city list (under about 1,000 people):
//   Austria,Hallstatt,2025,,47.562,13.649
//
// A mistake in the file stops the build with a message, and the live site stays as it was.

const ID = "virtual:trips";
const file = (p: string) => path.resolve(__dirname, "..", p);

const fold = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/ø/g, "o")
    .replace(/ł/g, "l")
    .replace(/ß/g, "ss")
    .replace(/[’'.-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

// "2025", "2025-05" or "2025-05-03", and a day that exists
const isDate = (s: string) => {
  if (!/^\d{4}(-\d\d){0,2}$/.test(s)) return false;
  const full = `${s}-01-01`.slice(0, 10);
  const day = new Date(`${full}T00:00:00Z`);
  return !Number.isNaN(day.getTime()) && day.toISOString().startsWith(full);
};

const buildTrips = () => {
  const read = (p: string) => fs.readFileSync(file(p), "utf8");
  const topology = JSON.parse(read("public/trips-map.json")) as Topology<{ regions: GeometryCollection<{ c: string; n: string }> }>;
  const shapes = feature(topology, topology.objects.regions).features;
  const regions = shapes.map((s) => s.properties);
  const problems: string[] = [];

  // The region of a country that holds a point, or the nearest one for a point just off the simplified coast
  const regionAt = (country: string, point: [number, number]) => {
    let nearest = -1;
    let distance = 0.01; // radians, about 60 km
    for (const [i, { geometry: g, properties }] of shapes.entries()) {
      if (properties.c !== country || !g || (g.type !== "Polygon" && g.type !== "MultiPolygon")) continue;
      for (const coordinates of g.type === "Polygon" ? [g.coordinates] : g.coordinates) {
        const polygon = { type: "Polygon" as const, coordinates };
        if (geoArea(polygon) < 6.3 && geoContains(polygon, point)) return i;
        for (const vertex of coordinates[0]) {
          const d = geoDistance(vertex as [number, number], point);
          if (d < distance) [nearest, distance] = [i, d];
        }
      }
    }
    return nearest;
  };

  const rows = csvParse(read("src/data/trips.csv").trim()).filter((r) => {
    if (r.country?.trim() && r.city?.trim()) return true;
    if (Object.values(r).some((value) => value?.trim())) problems.push(`"${Object.values(r).join(",")}" needs a country and a city.`);
    return false;
  });
  const countries = new Set(regions.map((r) => r.c));
  const wanted = new Set(rows.map((r) => fold(r.city.split(", ")[0])));
  // Ordered by population, so the first match in a country is the largest city of that name
  const cities = read("scripts/cities.csv")
    .split("\n")
    .slice(1)
    .map((line) => line.split(","))
    .filter(([, , , name]) => name && wanted.has(fold(name)))
    .map(([lon, lat, region, name]) => ({ lon: +lon, lat: +lat, region: +region, key: fold(name) }));

  const places = new Map<string, { city: string; country: string; region: number; lon: number; lat: number; home: boolean; dates: string[] }>();
  for (const row of rows) {
    const country = row.country.trim();
    const [city, area] = row.city.trim().split(", ");
    if (!countries.has(country)) {
      problems.push(`the country "${country}" (for ${city}) is not on the map. Use its full English name, such as United Kingdom.`);
      continue;
    }
    const lat = row.lat?.trim();
    const lon = row.lon?.trim();
    let match = cities.find(
      (c) => c.key === fold(city) && regions[c.region].c === country && (!area || fold(regions[c.region].n) === fold(area)),
    );
    if (lat || lon) {
      const region = lat && lon ? regionAt(country, [+lon, +lat]) : -1;
      match = region < 0 ? undefined : { lat: +lat!, lon: +lon!, region, key: fold(city) };
      if (!match) {
        problems.push(`the lat and lon for ${city} are not in ${country}. Check them, and that both are filled in.`);
        continue;
      }
    }
    if (!match) {
      problems.push(`"${row.city}, ${country}" was not found. Check the spelling, or add its lat and lon if it is a small place.`);
      continue;
    }
    const { region } = match;
    const id = `${region}|${match.key}`;
    const place = places.get(id) ?? { city, country, region, lon: match.lon, lat: match.lat, home: false, dates: [] };
    const date = row.date?.trim() ?? "";
    if (isDate(date)) place.dates.push(date);
    else if (date) problems.push(`the date "${date}" for ${city} is not valid. Use 2025-05-03, 2025-05 or 2025.`);
    place.home ||= /^(yes|y|true|1)$/i.test(row.home?.trim() ?? "");
    places.set(id, place);
  }
  if (problems.length) throw new Error(`Please fix src/data/trips.csv:\n${problems.map((p) => `- ${p}`).join("\n")}`);
  return [...places.values()];
};

export const trips = (): Plugin => ({
  name: "trips",
  resolveId: (id) => (id === ID ? `\0${ID}` : undefined),
  load(id) {
    if (id !== `\0${ID}`) return;
    this.addWatchFile(file("src/data/trips.csv"));
    return `export default ${JSON.stringify(buildTrips())}`;
  },
});
