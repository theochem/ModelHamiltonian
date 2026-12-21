"""GPT-3 based Hamiltonian generator."""

import json
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
import toml
from moha.toml_tools.tools import dict_to_ham
import json
from pathlib import Path


def map_to_toml(funcs):
    """Functin that maps the dictionary to the toml-like dictionary.

    Parmaeters:
    -----------
    funcs: dict
        The dictionary that contains the function arguments

    Returns
    -------
    toml_dict: dict
        The dictionary that contains the toml-like arguments

    """
    toml_dict = {}
    toml_dict["control"] = {}
    toml_dict["system"] = {}
    toml_dict["model"] = {}

    # check if values under norb and nelec are non-zero
    if not funcs.get("norb", None):
        funcs["norb"] = funcs["nelec"]
    if not funcs.get("nelec", None):
        funcs["nelec"] = funcs["norb"]

    # loop over the dictionary and map it to the toml file
    for key, value in funcs.items():
        if key in ["save_integrals",
                   "integral_format",
                   "outdir",
                   "prefix"]:
            toml_dict["control"][key] = value
            if key == "save_integrals":
                if isinstance(value, str):
                    toml_dict["control"][key] = value.lower() == "true"
                else:
                    toml_dict["control"][key] = bool(value)

        elif key in ["bc",
                     "norb",
                     "nelec",
                     "symmetry",
                     "moltype",
                     "Lx", "Ly"]:
            if key == 'symmetry':
                value = int(value)
            toml_dict["system"][key] = value
        else:
            toml_dict["model"][key] = value

    # specify prefix if not specified
    default_prefix = toml_dict['model'].get('hamiltonian', 'ModelHamiltonian')
    toml_dict['control']['prefix'] = toml_dict['control'].get(
        'prefix', default_prefix
    )
    return toml_dict


def load_config():
    """Load OpenAI API key and model type from config.txt file.

    Returns
    -------
    OPENAI_API_KEY : str
        OpenAI API key
    GPT_MODEL : str
        GPT model type

    """
    config_path = Path(__file__).parent / "config.toml"
    config = toml.load(config_path)
    OPENAI_API_KEY = config["key"]
    GPT_MODEL = config["model"]

    return OPENAI_API_KEY, GPT_MODEL


@retry(wait=wait_random_exponential(multiplier=1, max=100),
       stop=stop_after_attempt(3))
def chat_completion_request(messages, model, client,
                            tools=None,
                            tool_choice=None):
    """Request ChatCompletion from OpenAI API.

    Parameters
    ----------
    messages : list
        List of messages
    model : str
        GPT model type
    client : OpenAI
        OpenAI client
    tools : dict
        Tools dictionary
    tool_choice : dict
        Tool choice dictionary

    Returns
    -------
    response : dict
        ChatCompletion response

    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
        )
        return response
    except Exception as e:
        print("Unable to generate ChatCompletion response")
        print(f"Exception: {e}")
        return e


def read_promt():
    """Read prompt from user.

    Returns
    -------
    prompt : str
        User input prompt

    """
    prompt = input("Describe Hamiltonian that needs to be generated: ")
    return prompt


def _confirm_file_write(toml_dict):
    """Ask the user to confirm writing integrals from an LLM config.

    Parameters
    ----------
    toml_dict: dict
        Parsed TOML-like configuration dictionary.

    Returns
    -------
    bool
        True if the user explicitly confirms writing files, False otherwise.

    """
    outdir = toml_dict["control"].get("outdir", ".")
    prefix = toml_dict["control"].get("prefix", "ModelHamiltonian")
    fmt = toml_dict["control"].get("integral_format", "fcidump")
    answer = input(
        f"LLM requested saving integrals to '{outdir}/{prefix}.{fmt}'. "
        "Proceed? [y/N]: "
    )
    return answer.strip().lower() in {"y", "yes"}


def generate_ham(prompt, confirm_save=None, base_dir=None):
    """Generate Hamiltonian from prompt.

    Parameters
    ----------
    prompt : str
        User input prompt
    confirm_save : bool, optional
        Whether to allow saving integrals to disk when requested by the LLM.
        If None (default), prompts for interactive user confirmation.
    base_dir : str or Path, optional
        Allowed base directory for file operations. Defaults to the current
        working directory.

    Returns
    -------
    ham : dict
        Model Hamiltonian

    """
    # get api key and model type
    OPENAI_API_KEY, GPT_MODEL = load_config()
    # load tools from tools.json file
    tools_path = Path(__file__).parent / "tools.json"
    with open(tools_path, "rb") as tools_file:
        tools = json.load(tools_file)
    # initialize model
    client = OpenAI(api_key=OPENAI_API_KEY)
    # initialize messages
    messages = []
    messages.append({"role": "system",
                    "content":
                    "You will be given a description of Hamiltonian.\
                     You need to map it to the correct keywords and describe the generated system."})  # noqa E128
    messages.append({"role": "system",
                    "content":
                    "Don't make assumptions about what values to plug into functions."})  # noqa E128
    tmp = {"role": "user"}

    # add prompt to messages
    tmp["content"] = prompt
    messages.append(tmp)

    # get chat completion response
    chat_response = chat_completion_request(model=GPT_MODEL, client=client,
                                            messages=messages, tools=tools)

    funcs = chat_response.choices[0].\
        message.to_dict()['tool_calls'][0]['function']['arguments']
    dct = json.loads(funcs)
    try:
        print(dct['explanation'])
    # if explanation is not present, raise KeyError
    except KeyError:
        funcs = chat_response.choices[0].\
            message.to_dict()['tool_calls'][0]['function']['arguments']
        dct = json.loads(funcs)
        try:
            print(dct['explanation'])
        except KeyError:
            raise ValueError("Unexpected error occurred. Please try again.")

    # convert chat response to Hamiltonian
    toml_dict = map_to_toml(dct)
    if toml_dict["control"].get("save_integrals"):
        if confirm_save is False or (
            confirm_save is None and not _confirm_file_write(toml_dict)
        ):
            toml_dict["control"]["save_integrals"] = False
    ham = dict_to_ham(toml_dict, base_dir=base_dir)
    return ham


if __name__ == "__main__":
    prompt = read_promt()
    ham = generate_ham(prompt)
    print(ham)
    print("Hamiltonian generated successfully")
