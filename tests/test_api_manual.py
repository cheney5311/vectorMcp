import asyncio
import httpx
import time
import sys

BASE_URL = "http://localhost:8080"

async def wait_for_server():
    print("Waiting for server to start...")
    async with httpx.AsyncClient() as client:
        for _ in range(30):
            try:
                response = await client.get(f"{BASE_URL}/health")
                if response.status_code == 200:
                    print("Server is up!")
                    return True
            except Exception:
                pass
            await asyncio.sleep(1)
    print("Server failed to start in time.")
    return False

async def test_calculator():
    print("Testing calculator skill...")
    async with httpx.AsyncClient() as client:
        payload = {
            "skill_id": "calculator",
            "params": {
                "expression": "1 + 2 * 3"
            }
        }
        response = await client.post(f"{BASE_URL}/skills/execute", json=payload)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        
        if response.status_code == 200:
            data = response.json()
            # The structure is data -> result if using standardized response?
            # Based on http_server.py:
            # HTTPResponse.success(response.model_dump(), request_id)
            # SkillResponse model dump likely contains 'result' or 'output'
            # Let's inspect the output.
            print("Calculator test finished.")
        else:
            print("Calculator test FAILED (status code)")

async def test_list_skills():
    print("Testing list skills...")
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{BASE_URL}/skills")
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            count = data.get("count", 0)
            print(f"Found {count} skills.")
            # Print first 3 skills as sample
            skills = data.get("skills", [])
            for s in skills[:3]:
                print(f" - {s['skill_id']}: {s.get('description', '')}")
        else:
            print("List skills FAILED")

async def main():
    if await wait_for_server():
        await test_list_skills()
        await test_calculator()
    else:
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
