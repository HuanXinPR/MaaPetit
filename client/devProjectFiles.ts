import path from "path";
import { readFile, realpath, stat } from "node:fs/promises";
import type { Plugin } from "vite";

const ALLOWED_DIR_PREFIXES = [
  { prefix: "/tasks/", dir: "tasks" },
  { prefix: "/resource/", dir: "resource" },
  { prefix: "/options/", dir: "options" },
  { prefix: "/docs/", dir: "docs" },
] as const;

export const DEV_PROJECT_MIME_BY_EXT: Readonly<Record<string, string>> = {
  ".json": "application/json; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml",
};

function isInsideDir(candidatePath: string, rootDir: string): boolean {
  const rel = path.relative(rootDir, candidatePath);
  return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
}

export interface ResolvedDevProjectFile {
  filePath: string;
  contentType: string;
}

/**
 * Resolve a request pathname against the strict dev-server project file whitelist.
 * Returns null for malformed encodings, traversal segments, symlink escapes, or disallowed extensions.
 */
export async function resolveDevProjectFile(
  repoRoot: string,
  rawPathname: string,
): Promise<ResolvedDevProjectFile | null> {
  let pathname: string;
  try {
    pathname = decodeURIComponent(rawPathname);
  } catch {
    return null;
  }

  if (
    !pathname.startsWith("/") ||
    pathname.includes("\0") ||
    pathname.includes("\\") ||
    pathname.split("/").some((segment) => segment === "..")
  ) {
    return null;
  }

  let realRepoRoot: string;
  try {
    realRepoRoot = await realpath(repoRoot);
  } catch {
    return null;
  }

  let candidate: string;
  let allowedRealRoot: string;
  let exactFileMode = false;

  if (pathname === "/interface.json") {
    candidate = path.join(realRepoRoot, "interface.json");
    allowedRealRoot = realRepoRoot;
    exactFileMode = true;
  } else {
    const matched = ALLOWED_DIR_PREFIXES.find((entry) => pathname.startsWith(entry.prefix));
    if (!matched) return null;
    try {
      allowedRealRoot = await realpath(path.join(realRepoRoot, matched.dir));
    } catch {
      return null;
    }
    if (!isInsideDir(allowedRealRoot, realRepoRoot)) return null;
    const relInsideDir = pathname.slice(matched.prefix.length);
    if (!relInsideDir || relInsideDir.endsWith("/")) return null;
    candidate = path.resolve(allowedRealRoot, relInsideDir);
    if (!isInsideDir(candidate, allowedRealRoot)) return null;
  }

  const ext = path.extname(candidate).toLowerCase();
  const contentType = DEV_PROJECT_MIME_BY_EXT[ext];
  if (!contentType) return null;

  let realCandidate: string;
  try {
    realCandidate = await realpath(candidate);
  } catch {
    return null;
  }

  if (exactFileMode) {
    if (
      path.dirname(realCandidate) !== realRepoRoot ||
      path.basename(realCandidate) !== "interface.json"
    ) {
      return null;
    }
  } else if (!isInsideDir(realCandidate, allowedRealRoot)) {
    return null;
  }

  try {
    const info = await stat(realCandidate);
    if (!info.isFile()) return null;
  } catch {
    return null;
  }

  return { filePath: realCandidate, contentType };
}

export function devProjectFiles(repoRoot: string): Plugin {
  return {
    name: "dev-project-files",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use(async (request, response, next) => {
        if (request.method !== "GET" && request.method !== "HEAD") return next();
        let rawPathname: string;
        try {
          rawPathname = new URL(request.url ?? "/", "http://localhost").pathname;
        } catch {
          return next();
        }
        const resolved = await resolveDevProjectFile(repoRoot, rawPathname);
        if (!resolved) return next();
        try {
          const bytes = await readFile(resolved.filePath);
          response.setHeader("Content-Type", resolved.contentType);
          response.setHeader("Cache-Control", "no-cache");
          response.setHeader("X-Content-Type-Options", "nosniff");
          response.end(request.method === "HEAD" ? undefined : bytes);
        } catch {
          next();
        }
      });
    },
  };
}
