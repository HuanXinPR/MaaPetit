import { afterEach, describe, expect, it, vi } from 'vitest';
import { AGGREGATOR_CHANNELS, CHANNEL_ENDPOINT_MAP, CHANNEL_SITE_URLS, detectWindowRollover, nextChannelResetMs, formatCountdownHMS, filterClientItems, sortClientItems, validateIdentityInput, validateShopPublishInput, validateVegetableRows, validateFlowerRows, validateConsignmentInput, validateWantedInput, extractOwnerEntriesFromMutationResponse, extractWantedMatches, getItemLikes, getItemOfferCount, getItemAuthorUid, getMyWantedOfferIds, setMyWantedOfferId, loadSavedViewMode, saveViewMode } from '../src/components/aggregator/aggregatorUtils';
import { responseBelongsToWindow } from '../src/components/aggregator/useAggregatorFeed';
import { aggregatorWindowKey } from '../src/services/aggregatorService';
import en from '../src/i18n/locales/en-US';
import cn from '../src/i18n/locales/zh-CN';
import tw from '../src/i18n/locales/zh-TW';
import ja from '../src/i18n/locales/ja-JP';
import ko from '../src/i18n/locales/ko-KR';
import type { AggregatorFetchResponse } from '../src/types/aggregator';
import { getAggregatorErrorKey } from '../src/components/aggregator/aggregatorUtils';

describe('aggregator errors shown to users', () => {
  it.each([
    ['INVALID_REQUEST', 'errors.invalidRequest'],
    ['MUTATION_REJECTED', 'errors.rejected'],
    ['RATE_LIMITED', 'errors.rateLimited'],
    ['UPSTREAM_UNAVAILABLE', 'errors.unavailable'],
    ['WINDOW_RESET', 'resetNotice'],
  ])('translates %s across IPC, legacy JSON and HTTP errors', (code, key) => {
    const error = { code, message: 'Internal English detail with private-token' };
    for (const cause of [error, { error }, JSON.stringify({ error }), new Error(JSON.stringify({ error })), new Error(`API POST /aggregator/mutate failed (502): ${JSON.stringify({ error })}`)]) {
      expect(getAggregatorErrorKey(cause)).toBe(`aggregator.${key}`);
    }
  });
  it.each([null, undefined, {}, new Error('Internal server error: private-token'), '<html>Bad gateway</html>', '{broken JSON', { error: { code: 'UNKNOWN', message: '后端内部字段 private-token' } }])('uses a local fallback for unexpected errors: %s', cause => {
    expect(getAggregatorErrorKey(cause)).toBe('aggregator.operationFailed');
  });
  it.each([[429, 'rateLimited'], [403, 'rejected'], [503, 'unavailable']])('handles HTTP %s without exposing an unstructured body', (status, key) => {
    expect(getAggregatorErrorKey(new Error(`API POST /aggregator/mutate failed (${status}): <html>private-token</html>`))).toBe(`aggregator.errors.${key}`);
  });
});

afterEach(() => vi.unstubAllGlobals());
const identity = { starCode: 'AB12CD34', authorName: 'fixture', authorUid: '123456789' };
const now = Date.parse('2026-12-08T12:00:00+08:00');
describe('channel and reset view model', () => {
  it('covers five flat channels and authorized original URLs', () => {
    expect(AGGREGATOR_CHANNELS).toHaveLength(5);
    expect(new Set(AGGREGATOR_CHANNELS.map(c => CHANNEL_ENDPOINT_MAP[c])).size).toBe(5);
    expect(AGGREGATOR_CHANNELS.every(c => CHANNEL_SITE_URLS[c].startsWith('https://xbgd.sanha2333.cn/trade/'))).toBe(true);
  });
  it('detects exact reset boundaries without treating initial mount as rollover', () => {
    expect(detectWindowRollover('vegetable_prices', '', now).rolledOver).toBe(false);
    expect(detectWindowRollover('vegetable_prices', aggregatorWindowKey('vegetable_prices', now - 1), now).rolledOver).toBe(true);
    expect(nextChannelResetMs('vegetable_price', now)).toBe(Date.parse('2026-12-08T20:00:00+08:00'));
    expect(nextChannelResetMs('shop', now)).toBe(Date.parse('2026-12-09T06:00:00+08:00'));
    expect(nextChannelResetMs('wanted', now)).toBeNull();
    expect(formatCountdownHMS(3_661_000)).toBe('01:01:01'); expect(formatCountdownHMS(-1)).toBe('00:00');
  });
  it('rejects stale-window responses and filters timestamp/identity/hidden items before display', () => {
    const response = { endpoint: 'vegetable_prices', windowKey: aggregatorWindowKey('vegetable_prices', now - 1) } as AggregatorFetchResponse;
    expect(responseBelongsToWindow(response, now)).toBe(false);
    const items = [{ id: 1, star_code: 'AB12CD34', created_at: '2026-12-08 11:59:59' }, { id: 2, star_code: 'AB12CD34', created_at: '2026-12-08 12:00:00' }, { id: 3, author_name: 'other' }];
    expect(filterClientItems('vegetable_price', items, { now, search: 'ab12' }).map(i => i.id)).toEqual([2]);
    expect(filterClientItems('consignment', items, { hiddenConsignmentIds: new Set(['1', '3']) }).map(i => i.id)).toEqual([2]);
  });
  it('sorts the loaded page by time, name or likes without mutating cached data', () => {
    const items = [{ id: 1, item_name: 'B', likes: 2, created_at: '2026-12-08T12:00:00Z' }, { id: 2, item_name: 'A', likes: 5, created_at: '2026-12-08T13:00:00Z' }];
    expect(sortClientItems(items, 'likes').map(i => i.id)).toEqual([2, 1]);
    expect(sortClientItems(items, 'name').map(i => i.id)).toEqual([2, 1]);
    expect(sortClientItems(items, 'recent').map(i => i.id)).toEqual([2, 1]);
    expect(sortClientItems(items, 'oldest').map(i => i.id)).toEqual([1, 2]);
    expect(items.map(i => i.id)).toEqual([1, 2]);
  });
});
describe('all publishing forms validate before issuing mutations', () => {
  it('validates identities and deduplicates shop batches with name/count limits', () => {
    expect(validateIdentityInput({ ...identity, requireStarCode: true })).toBeNull();
    expect(validateIdentityInput({ ...identity, authorUid: '123' })?.code).toBe('invalid_uid');
    expect(validateIdentityInput({ starCode: '', authorName: '', authorUid: '', requireStarCode: false })).toBeNull();
    expect(validateShopPublishInput({ ...identity, rawItemNames: 'one,two\none，three' })).toEqual({ error: null, itemNames: ['one', 'two', 'three'] });
    expect(validateShopPublishInput({ ...identity, rawItemNames: 'x'.repeat(16) }).error?.code).toBe('item_name_invalid');
    expect(validateShopPublishInput({ ...identity, rawItemNames: '' }).error?.code).toBe('items_empty');
  });
  it('validates independent friend identities and crop-specific price ranges', () => {
    const row = { starCode: identity.starCode, authorName: '', gameUid: '', cropName: '小麦', price: '6', note: '' };
    expect(validateVegetableRows([row, { ...row, starCode: 'CD34EF56', cropName: '番茄', price: '48' }])).toBeNull();
    expect(validateVegetableRows([{ ...row, price: '25' }])?.code).toBe('price_out_of_range');
    expect(validateVegetableRows([{ ...row, price: '' }])?.code).toBe('price_out_of_range');
    expect(validateVegetableRows(Array.from({ length: 51 }, () => row))?.code).toBe('items_too_many');
  });
  it('validates flower batches, consignments and wanted quantities', () => {
    expect(validateFlowerRows([{ flower: '雏菊', starCode: identity.starCode }])).toBeNull();
    expect(validateFlowerRows([{ flower: '', starCode: identity.starCode }])?.code).toBe('flower_required');
    expect(validateConsignmentInput({ ...identity, items: [{ itemName: 'one', itemCount: '2' }] })).toBeNull();
    expect(validateConsignmentInput({ ...identity, items: [{ itemName: 'one', itemCount: '1.5' }] })?.code).toBe('item_count_invalid');
    expect(validateWantedInput({ ...identity, itemName: 'one', itemCount: '0' })?.code).toBe('item_count_invalid');
    expect(validateWantedInput({ ...identity, itemName: 'one', itemCount: '1' })).toBeNull();
  });
});
describe('response ownership, helper and view persistence', () => {
  it('extracts newly created tokens from batch/item/ticket shapes and never accepts unsafe IDs', () => {
    expect(extractOwnerEntriesFromMutationResponse({ action: 'create_shop_items_batch', upstreamStatus: 200, ownerToken: 'fixture-owner', data: { items: [{ id: 1 }, { id: 'safe', ownerToken: 'per-item' }, { id: '../invalid' }] } })).toEqual([{ id: '1', ownerToken: 'fixture-owner' }, { id: 'safe', ownerToken: 'per-item' }]);
    expect(extractOwnerEntriesFromMutationResponse({ action: 'create_vegetable_price', upstreamStatus: 200, ownerToken: null, data: { ticket: { id: 'ticket', ownerToken: 'fixture' } } })).toEqual([{ id: 'ticket', ownerToken: 'fixture' }]);
    expect(extractWantedMatches({ matches: [{ id: 1 }, null] })).toEqual([{ id: 1 }]);
    expect(getItemLikes({ id: 1, likes: -1 })).toBe(0); expect(getItemOfferCount({ id: 1, offer_count: 2 })).toBe(2);
  });
  it('persists only valid local helper IDs and view selection', () => {
    const values = new Map<string, string>(); vi.stubGlobal('localStorage', { getItem: (k: string) => values.get(k) ?? null, setItem: (k: string, v: string) => values.set(k, v) });
    expect(getMyWantedOfferIds()).toEqual([]); setMyWantedOfferId('safe-id', true); setMyWantedOfferId('../bad', true); expect(getMyWantedOfferIds()).toEqual(['safe-id']); setMyWantedOfferId('safe-id', false); expect(getMyWantedOfferIds()).toEqual([]);
    saveViewMode('list'); expect(loadSavedViewMode()).toBe('list');
    expect(getItemAuthorUid({ id: 1, author_uid: '123456789' })).toBe('123456789');
    expect(getItemAuthorUid({ id: 1, game_uid: 123456789 })).toBe('123456789');
  });
});
describe('five language completeness', () => {
  const flatten = (value: object, prefix = ''): Record<string, string> => Object.fromEntries(Object.entries(value).flatMap(([key, child]) => typeof child === 'string' ? [[prefix + key, child]] : Object.entries(flatten(child, `${prefix}${key}.`))));
  it('provides matching nonempty keys and interpolation tokens in every locale', () => {
    const expected = flatten(en.aggregator);
    for (const locale of [cn, tw, en, ja, ko]) {
      const current = flatten(locale.aggregator); expect(Object.keys(current).sort()).toEqual(Object.keys(expected).sort());
      for (const [key, value] of Object.entries(current)) { expect(value.trim()).not.toBe(''); expect((value.match(/\{\{\w+\}\}/g) ?? []).sort()).toEqual((expected[key].match(/\{\{\w+\}\}/g) ?? []).sort()); }
    }
  });
});
