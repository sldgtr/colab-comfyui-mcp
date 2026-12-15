import ast
import asyncio
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import nbformat

from mcp_server.workflow import ROOT

NOTEBOOK = ROOT / "colab" / "ComfyUI_Anima_Krea2_Colab.ipynb"


def read_notebook():
    return nbformat.read(NOTEBOOK, as_version=4)


def test_notebook_is_valid_and_all_code_compiles():
    notebook = read_notebook()
    nbformat.validate(notebook)
    ids = {cell.id for cell in notebook.cells}
    assert {"drive", "install", "models", "proxy-source", "start", "stop"} <= ids
    assert notebook.metadata["accelerator"] == "GPU"
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            compile(cell.source, f"{Path(NOTEBOOK).name}:{cell.id}", "exec")


def test_notebook_proxy_checks_bearer_before_forwarding():
    cell = next(cell for cell in read_notebook().cells if cell.id == "proxy-source")
    source = ast.literal_eval(ast.parse(cell.source).body[0].value)
    module = {"__name__": "notebook_proxy"}
    exec(compile(source, "notebook_proxy", "exec"), module)
    seen = []

    async def fake_comfy(request):
        assert "Authorization" not in request.headers
        seen.append((request.path, dict(request.query)))
        if request.path == "/view":
            return web.Response(body=b"png-content", content_type="image/png")
        if request.path == "/prompt":
            assert await request.json() == {"prompt": {}}
        if request.path == "/upload/image":
            return web.json_response({"name": "ref.png", "subfolder": "", "type": "input"})
        return web.json_response({"system": {}, "devices": []})

    async def check():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", fake_comfy)
        async with TestServer(app) as upstream:
            proxy = module["create_proxy"]("test-secret", str(upstream.make_url("/")).rstrip("/"))
            async with TestClient(TestServer(proxy)) as client:
                auth = {"Authorization": "Bearer test-secret"}
                for headers in ({}, {"Authorization": "Bearer wrong"}):
                    async with client.get("/system_stats", headers=headers) as reply:
                        assert reply.status == 401
                    async with client.post("/prompt", headers=headers, json={}) as reply:
                        assert reply.status == 401
                assert seen == []
                async with client.get("/system_stats", headers=auth) as reply:
                    assert reply.status == 200
                    assert (await reply.json())["devices"] == []
                async with client.get("/object_info", headers=auth) as reply:
                    assert reply.status == 200
                async with client.post("/prompt", headers=auth, json={"prompt": {}}) as reply:
                    assert reply.status == 200
                async with client.get("/history/task-id", headers=auth) as reply:
                    assert reply.status == 200
                async with client.get("/view", headers=auth, params={
                    "filename": "image.png", "type": "output", "subfolder": "MCP", "preview": "webp",
                }) as reply:
                    assert reply.content_type == "image/png"
                    assert await reply.read() == b"png-content"
                async with client.get("/view", headers=auth, params={
                    "filename": "image.png", "type": "temp",
                }) as reply:
                    assert reply.status == 400
                async with client.get("/queue", headers=auth) as reply:
                    assert reply.status == 404
                async with client.post("/upload/image", json={}) as reply:
                    assert reply.status == 401
                async with client.post("/upload/image", headers=auth, json={}) as reply:
                    assert reply.status == 415
                from aiohttp import FormData
                form = FormData()
                form.add_field("image", b"png-bytes", filename="ref.png", content_type="image/png")
                async with client.post("/upload/image", headers=auth, data=form) as reply:
                    assert reply.status == 200
                    assert (await reply.json())["name"] == "ref.png"
                assert seen == [
                    ("/system_stats", {}), ("/object_info", {}), ("/prompt", {}), ("/history/task-id", {}),
                    ("/view", {"filename": "image.png", "subfolder": "MCP", "type": "output"}),
                    ("/upload/image", {}),
                ]

    asyncio.run(check())
