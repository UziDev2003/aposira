def test_gateway_documentation_keeps_its_namespace(client):
    headers = {"X-Forwarded-Prefix": "/commerce"}
    assert "'/commerce/openapi.json'" in client.get("/docs", headers=headers).text
    assert client.get("/openapi.json", headers=headers).json()["servers"] == [{"url": "/commerce"}]
    assert client.get("/openapi.json").json()["servers"] == [{"url": "/"}]
    assert "'/openapi.json'" in client.get("/docs").text
