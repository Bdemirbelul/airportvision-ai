import { categoryForClass } from "./sceneInventory.ts";

interface NamedDetection {
  className: string;
}

export interface SceneLayers {
  aircraft: boolean;
  groundVehicles: boolean;
  people: boolean;
  infrastructure: boolean;
  segmentation: boolean;
  trails: boolean;
  zoneNames: boolean;
}

export const DEFAULT_SCENE_LAYERS: SceneLayers = {
  aircraft: true,
  groundVehicles: false,
  people: false,
  infrastructure: false,
  segmentation: false,
  trails: true,
  zoneNames: true,
};

export function layerAccepts(layers: SceneLayers, className: string): boolean {
  const category = categoryForClass(className);
  if (category === "aircraft") return layers.aircraft;
  if (category === "ground_vehicle") return layers.groundVehicles;
  if (category === "person") return layers.people;
  return false;
}

export function filteredDetections<T extends NamedDetection>(items: T[], layers: SceneLayers, scene: boolean): T[] {
  if (!scene) return items;
  return items.filter((item) => layerAccepts(layers, item.className));
}

export function filteredTracks<T extends NamedDetection>(items: T[], layers: SceneLayers, scene: boolean): T[] {
  if (!scene) return items;
  return items.filter((item) => layerAccepts(layers, item.className));
}
