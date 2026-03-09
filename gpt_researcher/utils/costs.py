import tiktoken

# Per OpenAI Pricing Page: https://openai.com/api/pricing/
ENCODING_MODEL = "o200k_base"
# ENCODING_MODEL = "gpt-4.1"
INPUT_COST_PER_TOKEN = 0.000005
OUTPUT_COST_PER_TOKEN = 0.000015
IMAGE_INFERENCE_COST = 0.003825
EMBEDDING_COST = 0.02 / 1000000 # Assumes new ada-3-small


# Cost estimation is via OpenAI libraries and models. May vary for other models
def estimate_llm_cost(input_content: str, output_content: str) -> float:
    encoding = tiktoken.get_encoding(ENCODING_MODEL)
    input_tokens = encoding.encode(input_content)
    output_tokens = encoding.encode(output_content)
    input_costs = len(input_tokens) * INPUT_COST_PER_TOKEN
    output_costs = len(output_tokens) * OUTPUT_COST_PER_TOKEN
    return input_costs + output_costs


def estimate_llm_cost_and_tokens(input_content: str, output_content: str) -> tuple[float, int, int]:
    """
    Estimate LLM cost and return token counts.
    
    Args:
        input_content (str): The input content sent to the LLM
        output_content (str): The output content received from the LLM
        
    Returns:
        tuple[float, int, int]: A tuple containing (total_cost, input_tokens, output_tokens)
    """
    encoding = tiktoken.get_encoding(ENCODING_MODEL)
    input_tokens = encoding.encode(input_content)
    output_tokens = encoding.encode(output_content)
    input_token_count = len(input_tokens)
    output_token_count = len(output_tokens)
    input_costs = input_token_count * INPUT_COST_PER_TOKEN
    output_costs = output_token_count * OUTPUT_COST_PER_TOKEN
    total_cost = input_costs + output_costs
    return total_cost, input_token_count, output_token_count


def estimate_embedding_cost(model, docs):
    encoding = tiktoken.encoding_for_model(model)
    total_tokens = sum(len(encoding.encode(str(doc))) for doc in docs)
    return total_tokens * EMBEDDING_COST

