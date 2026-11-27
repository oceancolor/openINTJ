"""Start MCP for Blender socket server (port 9876) for formal-gate testing."""
import addon_utils
import bpy

# Enable the single-file addon if needed.
mod_name = "blender_mcp"
loaded = {m.__name__ for m in addon_utils.modules()}
if mod_name not in bpy.context.preferences.addons.keys():
    addon_utils.enable(mod_name, default_set=True, persistent=True)
    print(f"BlenderMCP: enabled addon {mod_name}")
else:
    print(f"BlenderMCP: addon already enabled {mod_name}")

scene = bpy.context.scene
if hasattr(scene, "blendermcp_port"):
    scene.blendermcp_port = 9876
if hasattr(scene, "blendermcp_auto_start_server"):
    scene.blendermcp_auto_start_server = True

try:
    bpy.ops.blendermcp.start_server()
    print("BlenderMCP: start_server operator invoked")
except Exception as e:
    print(f"BlenderMCP: start_server failed: {e}")
    # Fallback: construct server directly if operator unavailable
    try:
        import blender_mcp as bm

        server = bm.BlenderMCPServer(host="localhost", port=9876)
        server.start()
        print("BlenderMCP: direct BlenderMCPServer.start() ok")
    except Exception as e2:
        print(f"BlenderMCP: direct start failed: {e2}")
        raise

print("BlenderMCP: ready on localhost:9876")
