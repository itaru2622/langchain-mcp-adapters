import os
from pathlib import Path

from langchain_core.documents.base import Blob
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from tests.utils import IsLangChainID


async def test_multi_server_mcp_client(
    socket_enabled,
    websocket_server,
    websocket_server_port: int,
):
    """Test that MultiServerMCPClient can connect to multiple servers and load tools."""
    # Get the absolute path to the server scripts
    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
            "time": {
                "url": f"ws://127.0.0.1:{websocket_server_port}/ws",
                "transport": "websocket",
            },
        },
    )
    # Check that we have tools from both servers
    all_tools = await client.get_tools()

    # Should have 3 tools (add, multiply, get_weather)
    assert len(all_tools) == 4

    # Check that tools are BaseTool instances
    for tool in all_tools:
        assert isinstance(tool, BaseTool)

    # Verify tool names
    tool_names = {tool.name for tool in all_tools}
    assert tool_names == {"add", "multiply", "get_weather", "get_time"}

    # Check math server tools
    math_tools = await client.get_tools(server_name="math")
    assert len(math_tools) == 2
    math_tool_names = {tool.name for tool in math_tools}
    assert math_tool_names == {"add", "multiply"}

    # Check weather server tools
    weather_tools = await client.get_tools(server_name="weather")
    assert len(weather_tools) == 1
    assert weather_tools[0].name == "get_weather"

    # Check time server tools
    time_tools = await client.get_tools(server_name="time")
    assert len(time_tools) == 1
    assert time_tools[0].name == "get_time"

    # Test that we can call a math tool
    add_tool = next(tool for tool in all_tools if tool.name == "add")
    result = await add_tool.ainvoke({"a": 2, "b": 3})
    assert result == [{"type": "text", "text": "5", "id": IsLangChainID}]

    # Test that we can call a weather tool
    weather_tool = next(tool for tool in all_tools if tool.name == "get_weather")
    result = await weather_tool.ainvoke({"location": "London"})
    assert result == [
        {"type": "text", "text": "It's always sunny in London", "id": IsLangChainID}
    ]

    # Test the multiply tool
    multiply_tool = next(tool for tool in all_tools if tool.name == "multiply")
    result = await multiply_tool.ainvoke({"a": 4, "b": 5})
    assert result == [{"type": "text", "text": "20", "id": IsLangChainID}]

    # Test that we can call a time tool
    time_tool = next(tool for tool in all_tools if tool.name == "get_time")
    result = await time_tool.ainvoke({"args": ""})
    assert result == [{"type": "text", "text": "5:20:00 PM EST", "id": IsLangChainID}]


async def test_multi_server_connect_methods(
    socket_enabled,
    websocket_server,
    websocket_server_port: int,
):
    """Test the different connect methods for MultiServerMCPClient."""
    # Get the absolute path to the server scripts
    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")

    # Initialize client without initial connections
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "time": {
                "url": f"ws://127.0.0.1:{websocket_server_port}/ws",
                "transport": "websocket",
            },
        },
    )
    tool_names = set()
    async with client.session("math") as session:
        tools = await load_mcp_tools(session)
        assert len(tools) == 2
        result = await tools[0].ainvoke({"a": 2, "b": 3})
        assert result == [{"type": "text", "text": "5", "id": IsLangChainID}]

        for tool in tools:
            tool_names.add(tool.name)

    async with client.session("time") as session:
        tools = await load_mcp_tools(session)
        assert len(tools) == 1
        result = await tools[0].ainvoke({"args": ""})
        assert result == [
            {"type": "text", "text": "5:20:00 PM EST", "id": IsLangChainID}
        ]

        for tool in tools:
            tool_names.add(tool.name)

    assert tool_names == {"add", "multiply", "get_time"}


async def test_get_prompt():
    """Test retrieving prompts from MCP servers."""
    # Get the absolute path to the server scripts
    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            }
        },
    )
    # Test getting a prompt from the math server
    messages = await client.get_prompt(
        "math",
        "configure_assistant",
        arguments={"skills": "math, addition, multiplication"},
    )

    # Check that we got an AIMessage back
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    assert "You are a helpful assistant" in messages[0].content
    assert "math, addition, multiplication" in messages[0].content


async def test_get_resources_from_all_servers():
    """Test that get_resources loads resources from all servers."""
    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
        },
    )

    # Get all resources from all servers (no server_name specified)
    all_resources = await client.get_resources()

    # Should have resources from both servers
    assert len(all_resources) == 2
    assert all(isinstance(r, Blob) for r in all_resources)

    # Verify we have resources from both servers
    resource_uris = {str(r.metadata["uri"]) for r in all_resources}
    assert resource_uris == {"math://formulas", "weather://forecast"}

    # Verify resource content
    math_resource = next(
        r for r in all_resources if str(r.metadata["uri"]) == "math://formulas"
    )
    weather_resource = next(
        r for r in all_resources if str(r.metadata["uri"]) == "weather://forecast"
    )
    assert math_resource.data == "E = mc^2"
    assert weather_resource.data == "Sunny with a chance of clouds"


async def test_get_resources_from_specific_server():
    """Test that get_resources loads resources from a specific server."""
    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
        },
    )

    # Get resources from math server only
    math_resources = await client.get_resources(server_name="math")
    assert len(math_resources) == 1
    assert str(math_resources[0].metadata["uri"]) == "math://formulas"
    assert math_resources[0].data == "E = mc^2"

    # Get resources from weather server only
    weather_resources = await client.get_resources(server_name="weather")
    assert len(weather_resources) == 1
    assert str(weather_resources[0].metadata["uri"]) == "weather://forecast"
    assert weather_resources[0].data == "Sunny with a chance of clouds"


async def test_add_servers_runtime():
    """Test adding servers at runtime."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    # Start with one server
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
        }
    )

    # Verify initial state
    servers = client.get_servers()
    assert len(servers) == 1
    assert "math" in servers

    # Add new servers at runtime
    client.add_servers(
        {
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
        }
    )

    # Verify servers were added
    servers = client.get_servers()
    assert len(servers) == 2
    assert "math" in servers
    assert "weather" in servers

    # Verify tools from both servers are available
    all_tools = await client.get_tools()
    tool_names = {tool.name for tool in all_tools}
    assert "add" in tool_names  # from math
    assert "get_weather" in tool_names  # from weather


async def test_add_servers_duplicate_error():
    """Test that adding duplicate server names raises ValueError."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
        }
    )

    # Try to add server with existing name
    try:
        client.add_servers(
            {
                "math": {
                    "command": "python3",
                    "args": [math_server_path],
                    "transport": "stdio",
                },
            }
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "already exist" in str(e)
        assert "math" in str(e)


async def test_remove_server():
    """Test removing servers at runtime."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
        }
    )

    # Verify initial state
    assert len(client.get_servers()) == 2

    # Remove single server
    client.remove_server("math")
    servers = client.get_servers()
    assert len(servers) == 1
    assert "weather" in servers
    assert "math" not in servers

    # Verify only weather tools are available
    all_tools = await client.get_tools()
    tool_names = {tool.name for tool in all_tools}
    assert "get_weather" in tool_names
    assert "add" not in tool_names


async def test_remove_multiple_servers():
    """Test removing multiple servers at once."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
            "weather": {
                "command": "python3",
                "args": [weather_server_path],
                "transport": "stdio",
            },
        }
    )

    client.remove_server("math", "weather")

    servers = client.get_servers()
    assert len(servers) == 0


async def test_remove_server_not_found_error():
    """Test that removing non-existent server raises ValueError."""
    client = MultiServerMCPClient({})

    try:
        client.remove_server("nonexistent")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not found" in str(e)
        assert "nonexistent" in str(e)


async def test_get_servers():
    """Test getting server configurations."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
        }
    )

    servers = client.get_servers()

    # Verify structure
    assert isinstance(servers, dict)
    assert "math" in servers
    assert servers["math"]["command"] == "python3"
    assert servers["math"]["transport"] == "stdio"

    # Verify it returns a copy (modifying doesn't affect original)
    servers["math"]["command"] = "modified"
    assert client.get_servers()["math"]["command"] == "python3"


async def test_update_server_pattern():
    """Test updating a server using remove + add pattern."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python3",
                "args": [math_server_path],
                "transport": "stdio",
            },
        }
    )

    # Get original config
    original_config = client.get_servers()["math"]
    assert original_config["command"] == "python3"

    # Update pattern: remove + add
    client.remove_server("math")
    client.add_servers(
        {
            "math": {
                "command": "python",  # changed from python3
                "args": [math_server_path],
                "transport": "stdio",
            },
        }
    )

    # Verify update
    updated_config = client.get_servers()["math"]
    assert updated_config["command"] == "python"
    assert updated_config["args"] == [math_server_path]


async def test_dynamic_server_management_with_tools():
    """Test that add/remove servers operations are immediately reflected in get_tools()."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    # Start with empty client
    client = MultiServerMCPClient({})

    # Initially should have no tools
    tools = await client.get_tools()
    assert len(tools) == 0

    # Add math server
    client.add_servers({
        "math": {
            "command": "python3",
            "args": [math_server_path],
            "transport": "stdio",
        }
    })

    # Verify math tools are now available
    tools = await client.get_tools()
    assert len(tools) == 2
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"add", "multiply"}

    # Add weather server
    client.add_servers({
        "weather": {
            "command": "python3",
            "args": [weather_server_path],
            "transport": "stdio",
        }
    })

    # Verify tools from both servers are available
    tools = await client.get_tools()
    assert len(tools) == 3
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"add", "multiply", "get_weather"}

    # Remove math server
    client.remove_server("math")

    # Verify only weather tools remain
    tools = await client.get_tools()
    assert len(tools) == 1
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"get_weather"}

    # Remove weather server
    client.remove_server("weather")

    # Verify no tools remain
    tools = await client.get_tools()
    assert len(tools) == 0

    # Add both servers back
    client.add_servers({
        "math": {
            "command": "python3",
            "args": [math_server_path],
            "transport": "stdio",
        },
        "weather": {
            "command": "python3",
            "args": [weather_server_path],
            "transport": "stdio",
        }
    })

    # Verify all tools are available again
    tools = await client.get_tools()
    assert len(tools) == 3
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"add", "multiply", "get_weather"}


async def test_get_tools_by_server_name_after_add():
    """Test that get_tools(server_name=...) works immediately after adding a server."""
    import os
    from pathlib import Path

    current_dir = Path(__file__).parent
    math_server_path = os.path.join(current_dir, "servers/math_server.py")
    weather_server_path = os.path.join(current_dir, "servers/weather_server.py")

    client = MultiServerMCPClient({})

    # Add servers
    client.add_servers({
        "math": {
            "command": "python3",
            "args": [math_server_path],
            "transport": "stdio",
        },
        "weather": {
            "command": "python3",
            "args": [weather_server_path],
            "transport": "stdio",
        }
    })

    # Get tools from specific server
    math_tools = await client.get_tools(server_name="math")
    assert len(math_tools) == 2
    math_tool_names = {tool.name for tool in math_tools}
    assert math_tool_names == {"add", "multiply"}

    weather_tools = await client.get_tools(server_name="weather")
    assert len(weather_tools) == 1
    assert weather_tools[0].name == "get_weather"

    # Remove math server
    client.remove_server("math")

    # Verify we can still get weather tools
    weather_tools = await client.get_tools(server_name="weather")
    assert len(weather_tools) == 1
    assert weather_tools[0].name == "get_weather"

    # Verify trying to get tools from removed server raises error
    try:
        await client.get_tools(server_name="math")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "math" in str(e)
        assert "Couldn't find a server" in str(e)
