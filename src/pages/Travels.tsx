import { useEffect, useRef, useState } from "react";
import Layout from "@/components/Layout";
import { createTripsMap, formatDate, type TripsMap } from "@/lib/tripsMap";
import places from "virtual:trips";

const sortedPlaces = [...places].sort((a, b) => a.country.localeCompare(b.country) || a.city.localeCompare(b.city));

const Travels = () => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const map = useRef<TripsMap | null>(null);
  const [caption, setCaption] = useState("");

  useEffect(() => {
    let gone = false;
    createTripsMap(canvas.current!, setCaption)
      .then((m) => {
        if (gone) m.destroy();
        else map.current = m;
      })
      .catch(() => setCaption("Couldn't load the map. Reload the page to try again."));
    return () => {
      gone = true;
      map.current?.destroy();
      map.current = null;
    };
  }, []);

  return (
    <Layout>
      <h1 className="text-2xl md:text-3xl font-bold mb-6">Travels</h1>

      {/* Wider than the text column, and as tall as the window allows */}
      <div className="relative left-1/2 -translate-x-1/2 w-[min(100vw-3rem,1200px)]">
        <canvas
          ref={canvas}
          tabIndex={0}
          role="application"
          aria-label="World map of the places I have visited. Arrow keys move it, plus and minus zoom. The places are listed after the map."
          className="block w-full h-[calc(100svh-23rem)] min-h-[min(22rem,65svh)] border border-border cursor-grab active:cursor-grabbing touch-none"
        />
        <p className="mt-2 text-sm text-muted-foreground" aria-live="polite">{caption || "Places I called home 🏡"}</p>
        {/* The same places for screen readers, which can't see the canvas */}
        <ul className="sr-only">
          {sortedPlaces.map(({ city, country, home, dates }) => (
            <li key={`${country} ${city}`}>
              {[`${city}, ${country}`, home && "lived here", ...[...dates].sort().map(formatDate)].filter(Boolean).join(", ")}
            </li>
          ))}
        </ul>
      </div>
    </Layout>
  );
};

export default Travels;
