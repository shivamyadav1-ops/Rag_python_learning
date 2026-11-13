import asyncio
import httpx


# ==============================================================================
# 1. Basic Fetch Function
# ==============================================================================
async def fetch(client: httpx.AsyncClient, url: str) -> dict:
    """
    Sends an async GET request to `url` using a shared `httpx.AsyncClient`.
    If the server returns a 4xx or 5xx code, `raise_for_status()` raises an exception.
    """
    resp = await client.get(url, timeout=10)
    resp.raise_for_status()  # Raises httpx.HTTPStatusError on 4xx / 5xx
    return {"url": url, "status": resp.status_code, "size": len(resp.text)}


# ==============================================================================
# 2. Defensive Fetch with Internal try/except
# ==============================================================================
async def safe_fetch(client: httpx.AsyncClient, url: str) -> dict:
    """
    Catches httpx.HTTPError inside the coroutine and returns a structured dictionary
    so the coroutine never raises an unhandled exception.
    """
    try:
        resp = await client.get(url, timeout=5)
        resp.raise_for_status()
        return {"url": url, "status": resp.status_code, "ok": True}
    except httpx.HTTPError as exc:
        # Handles connection errors, 4xx/5xx status codes, and timeouts gracefully
        return {"url": url, "status": None, "ok": False, "error": str(exc)}


# ==============================================================================
# 3. Main Runner Demonstrating asyncio.gather & Error Handling
# ==============================================================================
async def main():
    # Test URLs: Includes 2 valid URLs and 1 intentional 404 error
    urls = [
        "https://httpbin.org/get",
        "https://httpbin.org/uuid",
        "https://httpbin.org/status/404",  # Intentional error to demonstrate handling
    ]

    # Reusing a single AsyncClient uses HTTP connection pooling (much faster than creating one per request)
    async with httpx.AsyncClient() as client:

        # ----------------------------------------------------------------------
        # Pattern 1: Using asyncio.gather with return_exceptions=True
        # ----------------------------------------------------------------------
        # IMPORTANT:
        # 1. asyncio.gather expects COROUTINE OBJECTS (e.g., fetch(client, url)),
        #    NOT bare function references (e.g., fetch). Passing just the function
        #    name causes: "TypeError: An asyncio.Future, a coroutine or an awaitable is required".
        # 2. We use list unpacking (*tasks) to pass each coroutine as an argument.
        # 3. return_exceptions=True ensures that if one task fails, the others continue
        #    running, and the exception is returned as an element in `results` rather than crashing.
        print("=" * 65)
        print("Pattern 1: Unhandled exceptions captured by return_exceptions=True")
        print("=" * 65)

        tasks = [fetch(client, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for r in results:
            # Check if this specific result is an Exception object
            if isinstance(r, Exception):
                print(f"❌ Failed with Exception [{type(r).__name__}]: {r}")
            else:
                print(f"✅ Success: {r}")

        # ----------------------------------------------------------------------
        # Pattern 2: Using safe_fetch with internal try/except
        # ----------------------------------------------------------------------
        # In this pattern, each task handles its own errors and returns a dict with 'ok': True/False.
        print("\n" + "=" * 65)
        print("Pattern 2: Internal Error Handling with safe_fetch")
        print("=" * 65)

        safe_tasks = [safe_fetch(client, url) for url in urls]
        safe_results = await asyncio.gather(*safe_tasks)

        for r in safe_results:
            if r["ok"]:
                print(f"✅ Success: {r['url']} (Status: {r['status']})")
            else:
                print(f"⚠️ Handled Error for {r['url']}: {r['error']}")


# ==============================================================================
# Task Exercise: Concurrent API Fetcher
# ==============================================================================
import json
from pathlib import Path

URLS = [
    "https://jsonplaceholder.typicode.com/todos/1",
    "https://jsonplaceholder.typicode.com/todos/2",
    "https://jsonplaceholder.typicode.com/todos/3",
    "https://jsonplaceholder.typicode.com/todos/4",
    "https://jsonplaceholder.typicode.com/todos/5",
]

# TODO 1: Write async fetch_one(client, url) -> dict
#   GETs the URL, returns parsed JSON as dict
#   On any httpx.HTTPError, return {"url": url, "error": str(e)}
async def fetch_one(client: httpx.AsyncClient, url: str) -> dict:
    """Fetches a single URL using the shared client, handling HTTP errors."""
    try:
        # 1. client.get() is an async coroutine, so it MUST be awaited
        resp = await client.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as e:
        # Catches 4xx/5xx errors, timeouts, and network issues
        return {"url": url, "error": str(e)}


# TODO 2: Write async fetch_all(urls) -> list[dict]
#   Creates ONE shared AsyncClient
#   Fires all fetches concurrently with gather
#   Returns list of results
async def fetch_all(urls: list[str]) -> list[dict]:
    """Manages a shared AsyncClient context and gathers requests concurrently."""
    # 2. AsyncClient requires 'async with' (not synchronous 'with')
    async with httpx.AsyncClient() as client:
        tasks = [fetch_one(client, url) for url in urls]
        # 3. asyncio.gather is a coroutine/future, so it MUST be awaited
        results = await asyncio.gather(*tasks)
        return list(results)


# TODO 3: Write save_results(results, path="results.json") -> None
#   Saves the list of dicts to JSON file (sync is fine here)
def save_results(results: list[dict], path: str = "result.json") -> None:
    """Saves output dictionary list to a formatted JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


async def run_task():
    print("\n" + "=" * 65)
    print("Task Exercise: Fetching TODO items concurrently")
    print("=" * 65)
    print("Fetching...")
    results = await fetch_all(URLS)
    save_results(results, path="result.json")
    print(f"Done. {len(results)} results saved.")
    for r in results:
        print(" -", r.get("title") or r.get("error"))


if __name__ == "__main__":
    # Run the demo showing gather patterns
    asyncio.run(main())

    # Run the exercise task
    asyncio.run(run_task())