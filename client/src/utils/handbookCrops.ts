import data from '@/data/handbook/cropDetails.json';
import { CUISINE_RECIPES, expandPantrySelection, type IngredientId } from './cuisineRecipes';
import { cookingDetails } from './handbookCooking';

interface CropDetails {
  enName: string;
  twName: string;
  ingredientId: string;
  maxFruits: number;
  seasonRaw: string;
  seedName: string;
  seedEnName: string;
  seedShop: { name: string; prices: number[]; currency: string }[];
  fruits: Record<string, number>;
}

export const cropDetails: Readonly<Record<string, CropDetails>> = data.crops;
export const dreamcrownNotes = data.dreamcrownGuideNotes;

export function recipesForCrop(seedId: number) {
  const crop = cropDetails[seedId];
  if (!crop) return [];
  const ingredientId = crop.ingredientId.replaceAll('-', '_') as IngredientId;
  const pantry = expandPantrySelection([ingredientId]);
  const fruitIds = new Set(Object.values(crop.fruits).map(String));
  return CUISINE_RECIPES.filter((recipe) => {
    const detail = cookingDetails[recipe.name];
    if (detail?.slotItems.some((slot) => slot.some((id) => fruitIds.has(id)))) return true;
    return recipe.ingredients.some((slot) => slot.accepts.includes(ingredientId) ||
      (!detail && slot.accepts.some((accepted) => pantry.has(accepted))));
  });
}
