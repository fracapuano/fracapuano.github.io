import fs from "node:fs";
import path from "node:path";
import { csvParse } from "d3-dsv";
import type { Plugin } from "vite";

// Looks up the coordinates and region of every city in src/data/trips.csv while the site builds,
// so visitors don't have to download the list of all cities.
//
// To add a trip, add a line to trips.csv: country,city,date,home
// - date: 2025-05-03, 2025-05, 2025 or empty
// - home: "yes" for a city you have lived in, otherwise empty
// - for the smaller of two cities with the same name in one country, add its region and quote it:
//   United States,"Portland, Maine",2025-05-03,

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

const buildTrips = (warn: (message: string) => void) => {
  const read = (p: string) => fs.readFileSync(file(p), "utf8");
  const regions: { c: string; n: string }[] = JSON.parse(read("public/trips-map.json")).objects.regions.geometries.map(
    (g: { properties: { c: string; n: string } }) => g.properties,
  );
  const rows = csvParse(read("src/data/trips.csv").trim()).filter((r) => r.country?.trim() && r.city?.trim());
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
    const match = cities.find(
      (c) => c.key === fold(city) && regions[c.region].c === country && (!area || fold(regions[c.region].n) === fold(area)),
    );
    if (!match) {
      warn(`trips.csv: "${row.city}, ${country}" was not found and is left out. Check the spelling.`);
      continue;
    }
    const { lon, lat, region } = match;
    const id = `${region}|${match.key}`;
    const place = places.get(id) ?? { city, country, region, lon, lat, home: false, dates: [] };
    const date = row.date?.trim() ?? "";
    if (/^\d{4}(-\d\d){0,2}$/.test(date)) place.dates.push(date);
    else if (date) warn(`trips.csv: the date "${date}" for ${city} was not understood.`);
    place.home ||= /^(yes|y|true|1)$/i.test(row.home?.trim() ?? "");
    places.set(id, place);
  }
  return [...places.values()];
};

export const trips = (): Plugin => ({
  name: "trips",
  resolveId: (id) => (id === ID ? `\0${ID}` : undefined),
  load(id) {
    if (id !== `\0${ID}`) return;
    this.addWatchFile(file("src/data/trips.csv"));
    return `export default ${JSON.stringify(buildTrips((m) => this.warn(m)))}`;
  },
});
