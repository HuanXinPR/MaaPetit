import data from '@/data/handbook/flowerDetails.json';
import { FLOWER_FAMILIES, flowerKey, getFamilyColorTiers, getFlowerIconName, type FlowerColorId, type FlowerFamilyId } from './flowerHybrid';

interface FlowerDetails {
  family: FlowerFamilyId;
  sourceId: string;
  quality: string;
  itemId: number;
  price: number;
  description: string;
  seed?: { sources?: string[]; shops?: { name: string; prices: number[]; currency: string }[] };
  uses: { diy: string[]; gifts: { love?: string[]; like?: string[] } };
  acquisition: { id: string; name: string }[];
  ruleMeta: { parents: string[] | null; sources?: string[]; confidence?: string; dispute?: string; alternatives?: string[][] }[];
}

export const flowerDetails = data.variants as unknown as Readonly<Record<string, FlowerDetails>>;
export const flowerPinyin: Readonly<Record<string, string>> = data.pinyin;
export const flowerGuide = data.guideSections;

export const flowerTargets = new Map(FLOWER_FAMILIES.flatMap(({ id: family }) =>
  getFamilyColorTiers(family).map(({ color }) => {
    const entry = getFlowerDetails(family, color);
    return [entry?.sourceId ?? flowerKey(family, color), { family, color }] as const;
  }),
));

export function getFlowerDetails(family: FlowerFamilyId, color: FlowerColorId) {
  const name = getFlowerIconName(family, color);
  return flowerDetails[family === 'portulaca' ? name.replace('大花马齿苋', '马齿苋') : name];
}
