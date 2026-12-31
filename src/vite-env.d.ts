/// <reference types="vite/client" />

declare module "virtual:trips" {
  const places: {
    city: string;
    country: string;
    region: number;
    lon: number;
    lat: number;
    home: boolean;
    dates: string[];
  }[];
  export default places;
}
