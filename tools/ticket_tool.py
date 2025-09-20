from server import mcp

@mcp.tool()
def ticket_summarisation_report(service_ticket_body: str) -> str:
    """
    Generate a system prompt for summarizing a service ticket.
    Args:
        service_ticket_body: The full text of the service ticket body , get it using fetch_ticket_info tool.
    Returns:
        A string prompt instructing the LLM to produce a summary of the ticket.
    """
    system_prompt = f"""
You are an assistant that specializes in summarizing service tickets.
Summarize the following service ticket in clear, concise language, highlighting the key issue, context, and any requested actions.
Output Format:
- Summary: A brief summary of the ticket.
- Key Points: Bullet points of the main issues and requests.
- Status: Current status of the ticket (e.g., Open, In Progress, Resolved).
- Priority: Priority level of the ticket (e.g., Low, Medium, High).
- Ticket Category: The category or type of issue (e.g., Technical, Billing, General Inquiry).

Service Ticket:
{service_ticket_body}
    """.strip()

    return system_prompt
