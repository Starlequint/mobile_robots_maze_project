async def forward(node):
    #A motor target value of 300 moves Thymio at roughly 10 cm/s
    await node.set_variables(motors(300, 300))
    await client.sleep(1.5)

async def stop(node):
    #A motor target value of 300 moves Thymio at roughly 10 cm/s
    await node.set_variables(motors(0, 0))
    await client.sleep(0.2)

# Because Thymio's wheels are 95 mm apart, each wheel needs to travel ~74.6 mm along a circle to pivot 90° 
# (\(\frac{1}{4}\) of π × 95 mm). At a motor target speed of 250 (~100 mm/s), this takes roughly 0.75 s
async def right(node):
    await node.set_variables(motors(300, -300))
    await client.sleep(0.75)

async def left(node):
    await node.set_variables(motors(-300, 300))
    await client.sleep(0.75)

def motors(left, right):
    return {
        "motor.left.target": [left],
        "motor.right.target": [right]
    }

from tdmclient import ClientAsync
client = ClientAsync()
node = await client.wait_for_node()
await node.lock()
await node.watch(variables=True)
await node.wait_for_variables({
    "prox.horizontal",
    "prox.ground.delta",
    "motor.left.speed",
    "motor.right.speed",
    "motor.left.target",
    "motor.right.target"
})
await forward(node)
await stop(node)
await right(node)
await stop(node)
await node.unlock()