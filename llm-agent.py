async def agent_work(user_input, llm, tools, max_iterations=5):
    messages = [{"role": "user", "content": user_input}]
    for _ in range(max_iterations):
        response = await llm.generate(messages=messages, tools=tools)
        if not response.tool_calls:
            return response.content
        for tool_call in response.tool_calls:
            tool_name = tool_call.tool_name
            arguments = tool_call.arguments
            if tool_name not in tools:
                raise ValueError("Unknown tool")
            result = await tools[tool_name](**arguments)
            messages.append({"role": "tool", "content": str(result)})
    raise ValueError("Maximum number of iterations exceeded")