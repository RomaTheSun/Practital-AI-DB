# Крок 03. MCP

Сервер і клієнт використовують MCP `2025-11-25`, JSON-RPC 2.0 та stdio. Використано пряму реалізацію потрібної частини протоколу на стандартній бібліотеці Python. Під час списку сервер бере описи й схеми з `agent_tools.specs()`. Виклик іде через спільний `call_tool`.

Сервер MCP не слухає мережевих адрес. Єдиний мережевий процес у пакетному прогоні — Ollama моделі на `127.0.0.1:11434`, `localhost:11434` або `[::1]:11434`. Клієнт запускає stdio-сервер з обмеженим набором змінних середовища. MCP-слот запису має ім’я `mcp.json` та унікальну теку сеансу під `results/lab4/artifacts/mcp/`. Сервер використовує той самий захист шляху й записує трасу викликів під `results/lab4/mcp/`.

Команда `bash scripts/lab4_evidence.sh` зберігає результат `tools/list` у `results/lab4/mcp/tools.json` і результат `tools/call` для пошуку в `results/lab4/mcp/call.json`.

[Життєвий цикл MCP](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) · [Інструменти](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)
