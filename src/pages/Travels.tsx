import { useEffect, useRef, useState } from "react";
import Layout from "@/components/Layout";
import { createTripsMap, type TripsMap } from "@/lib/tripsMap";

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
          role="img"
          aria-label="World map with the places I have visited highlighted, and a house on the cities I have lived in"
          className="block w-full h-[calc(100svh-23rem)] min-h-[22rem] border border-border cursor-grab active:cursor-grabbing touch-none"
        />
        <p className="mt-2 text-sm text-muted-foreground" aria-live="polite">{caption || "Places I called home 🏡"}</p>
      </div>
    </Layout>
  );
};

export default Travels;
