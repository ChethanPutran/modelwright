"""MCP server for Modelwright: a thin adapter from MCP tools to the REST API, through the ``modelwright`` SDK.

Modules: ``config`` (environment settings), ``gateway`` (SDK calls off the event loop, with deadlines and plain error
sentences), ``results`` (the typed tool results and their size limit), ``tools`` (the tools), ``app`` (the HTTP app and
its token check), ``main`` (the ``modelwright-mcp`` command).
"""
