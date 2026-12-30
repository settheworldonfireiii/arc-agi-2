import anthropic

import openai

import fireworks

import re
import json
import json_repair


import os
from collections import deque

import numpy as np


import time
from pydantic import BaseModel
from pathlib import Path
from pydantic import TypeAdapter
import typing as T


from copy import deepcopy

import logging
logging.basicConfig(filename="run_log.txt", level=logging.INFO)


from render import *

GRID = list[list[int]]



class Example(BaseModel):
    input: GRID
    output: GRID


class TestInput(BaseModel):  # no output field: test answers are dropped on load
    input: GRID


class Challenge(BaseModel):
    id: str
    train: list[Example]
    test: list[TestInput]






#hyperparameter responsible for switching between the largest cluster and the cluster that has the closest unsolved 
# task closer to its center
p = 0.7

#hyperparameter cluster size
#n = 10

n = 10


ChallengeAdapter = TypeAdapter(dict[str, Challenge])




class ColorData(BaseModel):
    name: str
    hex: str
    rgb: tuple[int, int, int]


color_map: dict[int, ColorData] = {
    0: ColorData(name="black", hex="#000000", rgb=(0, 0, 0)),
    1: ColorData(name="blue", hex="#0074D9", rgb=(0, 40, 230)),
    2: ColorData(name="red", hex="#FF4136", rgb=(230, 20, 20)),
    3: ColorData(name="green", hex="#2ECC40", rgb=(46, 204, 64)),
    4: ColorData(name="yellow", hex="#FFDC00", rgb=(255, 255, 0)),
    5: ColorData(name="grey", hex="#AAAAAA", rgb=(170, 170, 170)),
    6: ColorData(name="pink", hex="#F012BE", rgb=(255, 0, 195)),
    7: ColorData(name="orange", hex="#FF851B", rgb=(255, 133, 27)),
    8: ColorData(
        name="purple", hex="#9d00ff", rgb=(157, 0, 255)
    ),  # is sky blue on normal visuals
    9: ColorData(name="brown", hex="#870C25", rgb=(139, 69, 19)),
}


spreadsheet_col_labels = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "AA",
    "AB",
    "AC",
    "AD",
]

def spreadsheet_ascii_grid(grid: np.ndarray, separator: str = "|") -> str:
    rows, cols = grid.shape
    assert cols <= 30
    assert rows <= 30

    cols_header_line = separator.join([" "] + spreadsheet_col_labels[:cols])
    rest = "\n".join(
        separator.join([str(i + 1)] + [str(x) for x in row])
        for i, row in enumerate(grid)
    )

    return f"{cols_header_line}\n{rest}"


def grid_to_ascii(
    grid: np.ndarray, separator: str = "|", spreadsheet_ascii: bool = False
) -> str:
    if spreadsheet_ascii:
        return spreadsheet_ascii_grid(grid, separator=separator)

    return "\n".join(separator.join(str(x) for x in row) for row in grid)


def array_to_str(grid: GRID) -> str:
    final_output = "["
    for i, row in enumerate(grid):
        final_output += f"{str(row)}"
        if i != len(grid) - 1:
            final_output += ","
    final_output += "]"
    return final_output


def grid_diffs_to_ascii(
    grid_input: np.ndarray, grid_output: np.ndarray, separator: str = "|"
) -> str:
    assert grid_input.shape == grid_output.shape
    row_nums = grid_input.shape[0]
    col_nums = grid_input.shape[1]
    diff_arr: list[list[str]] = [
        ["  --  " for col in range(col_nums)] for row in range(row_nums)
    ]
    # iterate through the rows and columns using the shape
    for row_ind in range(row_nums):
        for col_ind in range(col_nums):
            if grid_input[row_ind][col_ind] != grid_output[row_ind][col_ind]:
                diff_arr[row_ind][col_ind] = (
                    f"{grid_input[row_ind][col_ind]} -> {grid_output[row_ind][col_ind]}"
                )

    return "\n".join(separator.join(str(x) for x in row) for row in diff_arr)


def get_spreadsheet_notation_str(i, j, quote: bool = True):
    out = f"{spreadsheet_col_labels[j]}{i+1}"
    if quote:
        out = f'"{out}"'
    return out


def get_spreadsheet_notation_support_runs(rows_cols: list[tuple[int, int]]):
    row_cols_v = np.array(sorted(rows_cols, key=lambda x: (x[0], x[1])))

    running_str = ""

    idx = 0
    while idx < len(row_cols_v):
        r, c = row_cols_v[idx]

        count_in_a_row = 0
        for checking_idx, (n_r, n_c) in enumerate(row_cols_v[idx:]):
            if n_r == r and n_c == c + checking_idx:
                count_in_a_row += 1
            else:
                break

        if count_in_a_row > 4:
            start = get_spreadsheet_notation_str(r, c, quote=False)
            c_end = c + count_in_a_row - 1

            assert np.array_equal(row_cols_v[idx + count_in_a_row - 1], (r, c_end)), (
                row_cols_v[idx + count_in_a_row - 1],
                (r, c_end),
            )

            end = get_spreadsheet_notation_str(r, c_end, quote=False)

            running_str += f" {start} ... {end}"
            idx += count_in_a_row
        else:
            running_str += " " + get_spreadsheet_notation_str(r, c, quote=False)
            idx += 1

    return running_str



def content_blocks_from_matrix(
    *,
    matrix: GRID,
    _label: str,
    include_image: bool,
    use_ascii: bool,
    use_array: bool,
) -> list[dict[str, str]]:
    matrix = deepcopy(matrix)
    grid = np.array(matrix)
    x, y = grid.shape
    messages = [
        {"type": "text", "text": _label},
        {"type": "text", "text": f"Shape: {x} by {y}\n\n"},
    ]
    if include_image:
        messages.append(grid_to_base64_png_oai_content(grid=grid))
    if use_ascii:
        messages.append(
            {
                "type": "text",
                "text": f"ASCII representation:\n\n{grid_to_ascii(grid=grid, separator='|', spreadsheet_ascii=False)}\n\n",
            }
        )
    if use_array:
        messages.append({"type": "text", "text":f"array representation:\n\n{array_to_str(grid=matrix)}\n\n"})
    return messages


def does_grid_change_shape(challenge: Challenge) -> bool:
    for train in challenge.train:
        if np.array(train.input).shape != np.array(train.output).shape:
            return True
    return False



def content_from_challenge(
    challenge: Challenge,
    include_diffs: bool,
    include_image: bool,
    use_ascii: bool,
    use_array: bool,
) -> list[dict[str, T.Any]]:
    content = []
    for i, train in enumerate(challenge.train):
        example_number = i + 1
        # add input blocks
        content.extend(
            content_blocks_from_matrix(
                matrix=train.input,
                _label=f"# Example {example_number}\n\n## Input {example_number}\n\n",
                include_image=include_image,
                use_ascii=use_ascii,
                use_array=use_array,
            )
        )
        # add output blocks
        content.extend(
            content_blocks_from_matrix(
                matrix=train.output,
                _label=f"## Output {example_number}\n\n",
                include_image=include_image,
                use_ascii=use_ascii,
                use_array=use_array,
            )
        )
        if not does_grid_change_shape(challenge=challenge) and include_diffs:
            content.append(
                {
                    "type": "text",
                    "text": f"## Color changes between the Input and Output ASCII representation:\n\n"
                    f"{grid_diffs_to_ascii(grid_input=np.array(train.input), grid_output=np.array(train.output), separator='|')}\n\n",
                }
            )

    # TODO for now, only do the first test... Will have to treat these multi tests as multiple examples later
    # assert len(challenge.test) == 1
    content.extend(
        content_blocks_from_matrix(
            matrix=challenge.test[0].input,
            _label="# Additional input\n\n",
            include_image=include_image,
            use_ascii=use_ascii,
            use_array=use_array,
        )
    )

    return content

# NEXT : write the main orchestrator loop
# NEXT NEXT

# NEXT self.get_tasks, self.run_code

class Orchestrator:
    def __init__(self, writer: str, coder: str, selector: str, api_key_writer: str, api_key_coder: str, api_key_selector: str, num_tasks: int = 120, taskdir: str = "/ARC-AGI-2/data/training/", num_retries: int = 4):
        
        if writer[:3] == "gpt":
            self.writer = openai.OpenAI(api_key=api_key_writer)
            
        elif writer[:4] in ["haik", "sonn", "opus", "anth", "clau"]:
            self.writer = anthropic.Anthropic(api_key=api_key_writer)
        else:
            self.writer = fireworks.Fireworks(api_key=api_key_writer)
        self.writermodel = writer

        if coder[:3] == "gpt":
            self.coder = openai.OpenAI(api_key=api_key_coder)
        elif coder[:4] in ["haik", "sonn", "opus", "anth", "clau"]:
            self.coder = anthropic.Anthropic(api_key=api_key_coder)
        else:
            self.coder = fireworks.Fireworks(api_key=api_key_coder)
        self.codermodel = coder
        
        if selector == "hemens":
            self.selector = "hemens"
        else: 
            if selector[:3] == "gpt":
                self.selector = openai.OpenAI(api_key=api_key_selector)
            elif selector[:4] in ["haik", "sonn", "opus", "anth", "clau"]:
                self.selector = anthropic.Anthropic(api_key=api_key_selector)
            else:
                self.selector = fireworks.Fireworks(api_key=api_key_selector)
            self.selectormodel = selector
        self.num_tasks = num_tasks
        self.solved = [False for _ in range(self.num_tasks)]
        self.taskdir = str(os.getcwd()) + taskdir
        self.num_retries = num_retries

    def build_challenges_v2(
        self,
        challenges_path: Path
    ) -> dict[str, Challenge]:
        # Read every file in the directory and use the file_path prefix as the key in the challenges_j dictionary
        challenges_j = {}
        for file_path in sorted(challenges_path.iterdir()):
            if file_path.is_file() and file_path.suffix == ".json":
                with open(file_path) as f:
                    file_challenge = json.load(f)
                    # Use the file name without suffix as the key
                    key = file_path.stem
                    challenges_j[key] = file_challenge
                    challenges_j[key]["id"] = key
        return ChallengeAdapter.validate_python(challenges_j)

    def extract_rule(self, desc):
        match = re.search(r'={10}\s*\nTRANSFORMATION RULE:\s*\n(.*?)={10}', desc, re.DOTALL)
        return match.group(1).strip() if match else desc
      

    def call_writer(self, prompt: str, max_tokens: int = 8192):
        #number of attempts:
        for _ in range(3):
            try:
                print("MAXTOKS ", max_tokens)
                if isinstance(self.writer, anthropic.Anthropic):
                    response = self.writer.messages.create(
                        model=self.writermodel,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens,
                    )
                    content = response.content[0].text
                elif isinstance(self.writer, openai.OpenAI):
                    response = self.writer.responses.create(
                        model=self.writermodel,
                        input=prompt,
                        max_output_tokens=max_tokens,
                    )
                    content = response.output_text
                elif isinstance(self.writer, fireworks.Fireworks):
                    response = self.writer.responses.create(
                        model=self.writermodel,
                        input=prompt,
                        max_output_tokens=max_tokens,
                    )
                    content = response.output_text
                if content:
                    #time.sleep(2)
                    print("conteNtlength ", len(content))
                    return content
            except Exception as e:
                print("Error in call_writer:", e)   
            #time.sleep(2)
        print("conteNtlength ", len(content))
        return content
        
    
    
    def write_self_critique(self, task, prompt, code, output, json_task):
        critiqueprompt = f"""
        You are given a task description, an unsuccessful attempt, and maybe the chronology of previous unsuccessful attempts critiques. You need to write the critique of the last unsuccesful attempt.
        This is the task description: {task}
        This is the original task in json format: {json_task}
        This is the description of the task, and maybe the chronology of critique of previous attempts to solve this task: {prompt}.
        This is the last unsuccessful attempt{code}, and the resulting output{output}
        Looking at the task, its description, maybe the chronology of critique of the previous attempts, and especially at 
        the last unsuccessful attempt and the resulting output of this attempt, highlight what does the person or agent who solves it does wrong, and what can be improved,
        what can the person do better in solving this task?
        Limit the critique to 300, if you can do so without losing important information, maximum 600 words.
        """
        critique = self.call_writer(critiqueprompt, max_tokens = 1024)
        print("=====================================================")
        print("CRITIQUELEN ", len(critique))
        print("CRITIQUE ", critique)
        print("=====================================================")
        return critique


  
    
    #def write_description(self, tasks):
    #    descs = []
    #    for task in tasks:
    #        print("======================================")
    #        print("WHAT WE ARE WRITTING PROMPT TO ", task)
    #        print("======================================")
    #        prompt = """You will be given some number of paired example inputs and outputs. The outputs were produced by applying a transformation rule to the inputs. Your task is to determine the transformation rule and describe it proactively and thoroughly.\n\nThe inputs and outputs are each \"grids\". A grid is a rectangular matrix of integers between 0 and 9 (inclusive). These grids will be shown to you as grids of numbers (ASCII). The the grid of numbers corresponds to the coloured image is as follows: black: 0, blue: 1, red: 2, green: 3, yellow: 4, grey: 5, pink: 6, orange: 7, purple: 8, brown: 9.\n\nThe transformation rule maps from each input to a single correct output, so that a potential implementation in code must be exactly correct. Thus, you need to resolve all potential uncertainties you might have about the transformation rule. For instance, if the examples always involve some particular color being changed to another color in the output, but which color it is changed to varies between different examples, then you need to figure out what determines the correct output color. As another example, if some shape(s) or cells in the input are relocated or recolored, you need to determine which exact shapes should be relocated/recolored in the output and where they should be moved or what their color in the output should be. Whenever there are potential ambiguities/uncertainties in your current understanding of the transformation rule, you need to resolve them. You should resolve ambiguities and uncertainties by carefully analyzing the examples and using step by step reasoning.\n\nThe transformation rule might have multiple components and might be fairly complex. It's also reasonably common that the transformation rule has one main rule (e.g., replace cells in XYZ pattern with color ABC), but has some sort of exception (e.g., don't replace cells if they have color DEF). So, you should be on the lookout for additional parts or exceptions that you might have missed so far. Consider explicitly asking yourself (in writing): \"Are there any additional parts or exceptions to the transformation rule that I might have missed?\" (Rules don't necessarily have multiple components or exceptions, but it's common enough that you should consider it.)\n\nHere are some examples of transformation rules with multiple components or exceptions:\n\n- There is a grey grid with black holes that have different shapes and the rule is to fill in these holes with colored cells. Further, the color to use for each hole depends on the size of the hole (in terms of the number of connected cells). 1 cell holes are filled with pink, 2 cell holes are filled with blue, and 3 cell holes are filled with red.\n- The output is 3x3 while the input is 3x7. The output has red cells while the input has two \"sub-grids\" that are 3x3 and separated by a grey line in the middle. Each of the sub-grids has some colored cells (blue) and some black cells. The rule is to AND the two sub-grids together (i.e., take the intersection of where the two sub-grids are blue) and color the 3x3 cells in the output red if they are in the intersection and black otherwise.\n- The grey rectangular outlines are filled with some color in the output. Pink, orange, and purple are used to fill in the voids in different cases. The color depends on the size of the black void inside the grey outline where it is pink if the void has 1 cell (1x1 void), orange if the gap has 4 cells, and purple if the gap was 9 cells. For each void, all of the filled-in colors are the same.\n- The red shape in the input is moved. It is moved either horizontally or vertically. It is moved until moving it further would intersect with a purple shape.
    #        It is moved in the direction of the purple shape, that is, moved in whichever direction would involve it eventually intersecting with this purple shape.\n\nThese are just example rules; the actual transformation rule will be quite different. But, this should hopefully give you some sense of what transformation rules might look like.\n\nNote that in each of these cases, you would need to find the rule by carefully examining the examples and using reasoning. You would need to describe the transformation rule precisely and exhaustively, taking into account all possible cases and getting all of the details right (e.g., exactly where to place various things or exactly which color to use in each case). If the details aren't fully ironed out, you should do additional reasoning to do so before giving the answer .\n\nYou'll need to carefully reason in order to determine the transformation rule. Start your response by carefully reasoning in <reasoning></reasoning> tags.\n You follow a particular reasoning style. You break down complex problems into smaller parts and reason through them step by step, arriving at sub-conclusions before stating an overall conclusion. This reduces the extent to which you need to do large leaps of reasoning.\n\nYou reason in substantial detail for as long as is necessary to fully determine the transformation rule and resolve any ambiguities/uncertainties.
    #        The task itself is:{task}
    #        """
    #        desc = self.call_writer(prompt)
    #        descs.append(desc)
    #    return descs
    
    #def write_description(self, tasks, formatted_blocks):
    #    descs = []
    #    for task, blocks in zip(tasks, formatted_blocks):
    #        prompt = f"""You will be given some number of paired example inputs and outputs. The outputs were produced by applying a transformation rule to the inputs. Your task is to determine the transformation rule and describe it proactively and thoroughly.\n\nThe inputs and outputs are each \"grids\". A grid is a rectangular matrix of integers between 0 and 9 (inclusive). These grids will be shown to you as grids of numbers (ASCII). The the grid of numbers corresponds to the coloured image is as follows: black: 0, blue: 1, red: 2, green: 3, yellow: 4, grey: 5, pink: 6, orange: 7, purple: 8, brown: 9.\n\nThe transformation rule maps from each input to a single correct output, so that a potential implementation in code must be exactly correct. Thus, you need to resolve all potential uncertainties you might have about the transformation rule. For instance, if the examples always involve some particular color being changed to another color in the output, but which color it is changed to varies between different examples, then you need to figure out what determines the correct output color. As another example, if some shape(s) or cells in the input are relocated or recolored, you need to determine which exact shapes should be relocated/recolored in the output and where they should be moved or what their color in the output should be. Whenever there are potential ambiguities/uncertainties in your current understanding of the transformation rule, you need to resolve them. You should resolve ambiguities and uncertainties by carefully analyzing the examples and using step by step reasoning.\n\nThe transformation rule might have multiple components and might be fairly complex. It's also reasonably common that the transformation rule has one main rule (e.g., replace cells in XYZ pattern with color ABC), but has some sort of exception (e.g., don't replace cells if they have color DEF). So, you should be on the lookout for additional parts or exceptions that you might have missed so far. Consider explicitly asking yourself (in writing): \"Are there any additional parts or exceptions to the transformation rule that I might have missed?\" (Rules don't necessarily have multiple components or exceptions, but it's common enough that you should consider it.)\n\nHere are some examples of transformation rules with multiple components or exceptions:\n\n- There is a grey grid with black holes that have different shapes and the rule is to fill in these holes with colored cells. Further, the color to use for each hole depends on the size of the hole (in terms of the number of connected cells). 1 cell holes are filled with pink, 2 cell holes are filled with blue, and 3 cell holes are filled with red.\n- The output is 3x3 while the input is 3x7. The output has red cells while the input has two \"sub-grids\" that are 3x3 and separated by a grey line in the middle. Each of the sub-grids has some colored cells (blue) and some black cells. The rule is to AND the two sub-grids together (i.e., take the intersection of where the two sub-grids are blue) and color the 3x3 cells in the output red if they are in the intersection and black otherwise.\n- The grey rectangular outlines are filled with some color in the output. Pink, orange, and purple are used to fill in the voids in different cases. The color depends on the size of the black void inside the grey outline where it is pink if the void has 1 cell (1x1 void), orange if the gap has 4 cells, and purple if the gap was 9 cells. For each void, all of the filled-in colors are the same.\n- The red shape in the input is moved. It is moved either horizontally or vertically. It is moved until moving it further would intersect with a purple shape.
    #        It is moved in the direction of the purple shape, that is, moved in whichever direction would involve it eventually intersecting with this purple shape.\n\nThese are just example rules; the actual transformation rule will be quite different. But, this should hopefully give you some sense of what transformation rules might look like.\n\nNote that in each of these cases, you would need to find the rule by carefully examining the examples and using reasoning. You would need to describe the transformation rule precisely and exhaustively, taking into account all possible cases and getting all of the details right (e.g., exactly where to place various things or exactly which color to use in each case). If the details aren't fully ironed out, you should do additional reasoning to do so before giving the answer .\n\nYou'll need to carefully reason in order to determine the transformation rule. Start your response by carefully reasoning in <reasoning></reasoning> tags.\n You follow a particular reasoning style. You break down complex problems into smaller parts and reason through them step by step, arriving at sub-conclusions before stating an overall conclusion. This reduces the extent to which you need to do large leaps of reasoning.\n\nYou reason in substantial detail for as long as is necessary to fully determine the transformation rule and resolve any ambiguities/uncertainties.
    #        The task itself is:{task}
    #        """
    #        
    #        # Bilder aus den Blöcken extrahieren
    #        images = [b for b in blocks if b["type"] == "image_url"]
    #        
    #        if images and isinstance(self.writer, anthropic.Anthropic):
    #            # Anthropic Format: image_url → image mit base64 source
    #            content = []
    #            for img in images:
    #                url = img["image_url"]["url"]
    #                base64_data = url.split(",")[1]
    #                content.append({
    #                    "type": "image",
    #                    "source": {
    #                       "type": "base64",
    #                        "media_type": "image/png",
    #                        "data": base64_data,
    #                    }
    #                })
    #            content.append({"type": "text", "text": prompt})
    #            desc = self.call_writer(content)
    #            print("UNSER BESCHRIEBUNG ", desc)
    #       else:
    #            desc = self.call_writer(prompt)
    #        
    #        descs.append(desc)
    #    return descs

    def re_describe(self, task, formatted_block, jsons, critique, succ_desc, succ_code ):
        prompt = f"""You will be given some number of paired example inputs and outputs.
        The outputs were produced by applying a transformation rule to the inputs.
        Your task is to determine the transformation rule and describe it proactively and thoroughly.
        \n\n The inputs and outputs are each \"grids\". A grid is a rectangular matrix of integers between 0 and 9 (inclusive).
        These grids will be shown to you as grids of numbers (ASCII). 
        The the grid of numbers corresponds to the coloured image is as follows: black: 0, blue: 1, red: 2, green: 3, yellow: 4, grey: 5, pink: 6, orange: 7, purple: 8, brown: 9.\n\n
        The transformation rule maps from each input to a single correct output, so that a potential implementation in code must be exactly correct. 
        Thus, you need to resolve all potential uncertainties you might have about the transformation rule. 
        For instance, if the examples always involve some particular color being changed to another color in the output, but which color it is changed to varies between different examples, then you need to figure out what determines the correct output color. 
        As another example, if some shape(s) or cells in the input are relocated or recolored, you need to determine which exact shapes should be relocated/recolored in the output and where they should be moved or what their color in the output should be. 
        Whenever there are potential ambiguities/uncertainties in your current understanding of the transformation rule, you need to resolve them. 
        You should resolve ambiguities and uncertainties by carefully analyzing the examples and using step by step reasoning.\n\n
        The transformation rule might have multiple components and might be fairly complex. It's also reasonably common that the transformation rule has one main rule (e.g., replace cells in XYZ pattern with color ABC), but has some sort of exception (e.g., don't replace cells if they have color DEF). So, you should be on the lookout for additional parts or exceptions that you might have missed so far. Consider explicitly asking yourself (in writing): \"Are there any additional parts or exceptions to the transformation rule that I might have missed?\" (Rules don't necessarily have multiple components or exceptions, but it's common enough that you should consider it.)\n\nHere are some examples of transformation rules with multiple components or exceptions:\n\n- There is a grey grid with black holes that have different shapes and the rule is to fill in these holes with colored cells. Further, the color to use for each hole depends on the size of the hole (in terms of the number of connected cells). 1 cell holes are filled with pink, 2 cell holes are filled with blue, and 3 cell holes are filled with red.\n- The output is 3x3 while the input is 3x7. The output has red cells while the input has two \"sub-grids\" that are 3x3 and separated by a grey line in the middle. Each of the sub-grids has some colored cells (blue) and some black cells. The rule is to AND the two sub-grids together (i.e., take the intersection of where the two sub-grids are blue) and color the 3x3 cells in the output red if they are in the intersection and black otherwise.\n- The grey rectangular outlines are filled with some color in the output. Pink, orange, and purple are used to fill in the voids in different cases. The color depends on the size of the black void inside the grey outline where it is pink if the void has 1 cell (1x1 void), orange if the gap has 4 cells, and purple if the gap was 9 cells. For each void, all of the filled-in colors are the same.\n- The red shape in the input is moved. It is moved either horizontally or vertically. It is moved until moving it further would intersect with a purple shape. It is moved in the direction of the purple shape, that is, moved in whichever direction would involve it eventually intersecting with this purple shape.\n\nThese are just example rules; the actual transformation rule will be quite different. But, this should give you some sense of what transformation rules might look like.\n\n
        Note that in each of these cases, you would need to find the rule by carefully examining the examples and using reasoning. 
        You would need to describe the transformation rule precisely and exhaustively, taking into account all possible cases and getting all of the details right (e.g., exactly where to place various things or exactly which color to use in each case). If the details aren't fully ironed out, you should do additional reasoning to do so before giving the answer .\n\n
        You'll need to reason in chains of thought in order to determine the transformation rule. Start your response by carefully reasoning in <reasoning></reasoning> tags.\n You follow a particular reasoning style. You break down complex problems into smaller parts and reason through them step by step, arriving at sub-conclusions before stating an overall conclusion. This reduces the extent to which you need to do large leaps of reasoning.\n\nYou reason in substantial detail for as long as is necessary to fully determine the transformation rule and resolve any ambiguities/uncertainties.
        The task itself in the ASCII, diff between input and output and array format is:{task}
        The original task in json format is {jsons}
        After you finished all your deliberations, skip two lines,write the sign \"=\" ten times, from one more new line write \"TRANSFORMATION RULE: \" and, from one more new line, state the transformation rule to which you arrived as a result of your deliberations again, followed by ten more \"=\" signs.
        Previously, you have unsuccessfully described/solved this task. The critique of your previous attempt is {critique}
        Also, previously, you have successfully described a task that has some similarities with this task, and have successfully written code for it. The description of this task was as follows: 
        =====================SUCCESSFUL TASK DESCRIPTION FOR A TASK THAT HAS SIMILARITIES WITH THE CURRENT ONE====================================
        {succ_desc}, and
        the successful code for that task that you solved correctly was as follows: 
        =======================SUCCESSFUL CODE FOR A TASK THAT HAS SIMILARITIES WITH THE CURRENT ONE====================================
        {succ_code}
        """
        
        # Build interleaved content: prompt first, then all blocks in order
        content = [{"type": "text", "text": prompt}]
        
        for block in formatted_block:
            if block["type"] == "image_url" and isinstance(self.writer, anthropic.Anthropic):
                url = block["image_url"]["url"]
                base64_data = url.split(",")[1]
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64_data,
                    }
                })
            #else:
            #    content.append(block)
        
        desc = self.call_writer(content)
        logging.info(f"task description : {desc}")
        return desc

    def write_description(self, tasks, formatted_blocks, jsons):
        descs = []
        for task, blocks, json_task in zip(tasks, formatted_blocks, jsons):
            prompt = f"""You will be given some number of paired example inputs and outputs.
            The outputs were produced by applying a transformation rule to the inputs.
            Your task is to determine the transformation rule and describe it proactively and thoroughly.
            \n\n The inputs and outputs are each \"grids\". A grid is a rectangular matrix of integers between 0 and 9 (inclusive).
            These grids will be shown to you as grids of numbers (ASCII). 
            The the grid of numbers corresponds to the coloured image is as follows: black: 0, blue: 1, red: 2, green: 3, yellow: 4, grey: 5, pink: 6, orange: 7, purple: 8, brown: 9.\n\n
            The transformation rule maps from each input to a single correct output, so that a potential implementation in code must be exactly correct. 
            Thus, you need to resolve all potential uncertainties you might have about the transformation rule. 
            For instance, if the examples always involve some particular color being changed to another color in the output, but which color it is changed to varies between different examples, then you need to figure out what determines the correct output color. 
            As another example, if some shape(s) or cells in the input are relocated or recolored, you need to determine which exact shapes should be relocated/recolored in the output and where they should be moved or what their color in the output should be. 
            Whenever there are potential ambiguities/uncertainties in your current understanding of the transformation rule, you need to resolve them. 
            You should resolve ambiguities and uncertainties by carefully analyzing the examples and using step by step reasoning.\n\n
            The transformation rule might have multiple components and might be fairly complex. It's also reasonably common that the transformation rule has one main rule (e.g., replace cells in XYZ pattern with color ABC), but has some sort of exception (e.g., don't replace cells if they have color DEF). So, you should be on the lookout for additional parts or exceptions that you might have missed so far. Consider explicitly asking yourself (in writing): \"Are there any additional parts or exceptions to the transformation rule that I might have missed?\" (Rules don't necessarily have multiple components or exceptions, but it's common enough that you should consider it.)\n\nHere are some examples of transformation rules with multiple components or exceptions:\n\n- There is a grey grid with black holes that have different shapes and the rule is to fill in these holes with colored cells. Further, the color to use for each hole depends on the size of the hole (in terms of the number of connected cells). 1 cell holes are filled with pink, 2 cell holes are filled with blue, and 3 cell holes are filled with red.\n- The output is 3x3 while the input is 3x7. The output has red cells while the input has two \"sub-grids\" that are 3x3 and separated by a grey line in the middle. Each of the sub-grids has some colored cells (blue) and some black cells. The rule is to AND the two sub-grids together (i.e., take the intersection of where the two sub-grids are blue) and color the 3x3 cells in the output red if they are in the intersection and black otherwise.\n- The grey rectangular outlines are filled with some color in the output. Pink, orange, and purple are used to fill in the voids in different cases. The color depends on the size of the black void inside the grey outline where it is pink if the void has 1 cell (1x1 void), orange if the gap has 4 cells, and purple if the gap was 9 cells. For each void, all of the filled-in colors are the same.\n- The red shape in the input is moved. It is moved either horizontally or vertically. It is moved until moving it further would intersect with a purple shape. It is moved in the direction of the purple shape, that is, moved in whichever direction would involve it eventually intersecting with this purple shape.\n\nThese are just example rules; the actual transformation rule will be quite different. But, this should give you some sense of what transformation rules might look like.\n\n
            Note that in each of these cases, you would need to find the rule by carefully examining the examples and using reasoning. 
            You would need to describe the transformation rule precisely and exhaustively, taking into account all possible cases and getting all of the details right (e.g., exactly where to place various things or exactly which color to use in each case). If the details aren't fully ironed out, you should do additional reasoning to do so before giving the answer .\n\n
            You'll need to reason in chains of thought in order to determine the transformation rule. Start your response by carefully reasoning in <reasoning></reasoning> tags.\n You follow a particular reasoning style. You break down complex problems into smaller parts and reason through them step by step, arriving at sub-conclusions before stating an overall conclusion. This reduces the extent to which you need to do large leaps of reasoning.\n\nYou reason in substantial detail for as long as is necessary to fully determine the transformation rule and resolve any ambiguities/uncertainties.
            The task itself in the ASCII, diff between input and output and array format is:{task}
            The original task in json format is {json_task}
            After you finished all your deliberations, skip two lines,write the sign \"=\" ten times, from one more new line write \"TRANSFORMATION RULE: \" and, from one more new line, state the transformation rule to which you arrived as a result of your deliberations again, followed by ten more \"=\" signs.
            """
            
            # Build interleaved content: prompt first, then all blocks in order
            content = [{"type": "text", "text": prompt}]
            
            for block in blocks:
                if block["type"] == "image_url" and isinstance(self.writer, anthropic.Anthropic):
                    url = block["image_url"]["url"]
                    base64_data = url.split(",")[1]
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64_data,
                        }
                    })
                #else:
                #    content.append(block)
            
            desc = self.call_writer(content)
            logging.info(f"task description : {desc}")
            descs.append(desc)
        return descs

    

    def select_cluster(self, taskprompts, tasks):
        if self.selector == "hemens":
            nmcount = 0
            json_tasks = []
            try:
                for task, taskprompt in zip(tasks, taskprompts):
                    prompt = f"""You are given a list of tasks in json format, task prompts, and possibly critique of unsuccessful attempts \
                    to solve them and the prompts of the tasks that are similar to them. \
                    
                    The list of tasks is: {task} 
                    the list of prompts(descritpions), and possibly critique and prompts of similar tasks: {taskprompt}
                    Categorize them in terms of 6 tags, picking the best description in the corresponding list for each tag.
                    objects : [rectangle, line, outline, irregular, overlapping, multicolor, diagonal-lines, grid-layouts]
                    transformations: [copy, layering, filling, rotation, flipping, translation, scaling, recolor, draw-lines]
                    procedures: [search, agentic-program, convolutional-program, for-each, alignment, ordering]
                    invariances: [scale, orientation, size, max-min, topology, simmetry]
                    concepts: [relative-position, containment, adjacency, counting]
                    other: [novel-properties, data-dependent-grid, multi-sample-mapping, pattern-completion]

                    Produce a json output named "hemens".
                    """
                    text = self.call_writer(prompt)
                    match = re.search(r'"hemens"\s*:\s*\{', text)
                    if not match:
                        json_tasks.append(None)
                        nmcount += 1
                        continue
                    if nmcount >= 4:
                        print("No Hemens--based description of the tasks was produced. returning a random cluster ")
                        rng = np.random.default_rng()
                        random_integers = [rng.integers(0, self.num_tasks, size=n)]
                        return random_integers

                    start = match.end() - 1  # position of '{'

                    # Step 2: extract full JSON object via brace matching
                    depth = 0
                    for i in range(start, len(text)):
                        if text[i] == '{':
                            depth += 1
                        elif text[i] == '}':
                            depth -= 1
                            if depth == 0:
                                json_str = text[start:i+1]
                                break
                    else:
                        nmcount += 1
                        json_tasks.append(None)

                        continue
                    json_tasks.append(json.loads(json_str))
                    if nmcount >= 4:
                        print("No Hemens--based description of the tasks was produced. returning a random cluster ")
                        rng = np.random.default_rng()
                        random_integers = [rng.integers(0, self.num_tasks, size=n)]
                        return random_integers
            except Exception as e:
                print("Error in select_cluster ", e)

            
            sm = np.zeros((self.num_tasks, self.num_tasks))
            for i, itask in enumerate(json_tasks):
                for j, jtask in enumerate(json_tasks):
                    if i != j and itask is not None and jtask is not None:
                        #simsc = [itask[k] == jtask[k] for k in itask.keys()]
                        simsc = [itask[k] == jtask[k] for k in itask.keys() if k in jtask]

                        sm[i, j] = 1./sum(simsc) if sum(simsc) > 0 else 6
                    else:
                        sm[i, j] = 6
        else:
            tasklen = len(tasks)
            splt = tasklen/10
            response = None
            sm = None
            for j in range(0, tasklen, int(splt)):
                tasks_ = tasks[j:j+int(splt)]
                taskprompts_ = taskprompts[j:j+int(splt)]
                for attempt in range(3):
                    prompt = f"""You are given a list of tasks in json format, task prompts, and possibly critique of unsuccessful attempts \
                    to solve them and the prompts of the tasks that are similar to them. \
                    Please characterize the similarity between tasks. Formalize your characterization by creating a similarity distance \
                    matrix, where lower distance means more similar tasks, and the main diagonal is zeros, since it is the \
                    similarity distance between the task and itself. Write the result as a json object named "similarity_matrix".
                    The list of tasks is: {tasks_} 
                    the list of prompts, and possibly critique and prompts of similar tasks: {taskprompts_}
                    Tasks you previously clustered, if this is not the fisst batch, in form of the similarity matrix: {response}
                    Preprocessed simularity matrix from your previous output , if this is not the fisst batch: {sm}
                    Append to this similarity matrix"""
                    if isinstance(self.selector, anthropic.Anthropic):
                        response = self.selector.messages.create(
                            model=self.selectormodel,
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=8192,
                        )
                        content = response.content[0].text
                        match = re.search(r'\{.*?"similarity_matrix"\s*:\s*\[.*?\].*?\}', content, re.DOTALL)
                    elif isinstance(self.selector, openai.OpenAI):
                        response = self.selector.responses.create(
                            model=self.selectormodel,
                            input=prompt,
                            max_output_tokens=8192,
                        )
                        content = response.output_text
                        match = re.search(r'\{.*?"similarity_matrix"\s*:\s*\[.*?\].*?\}', content, re.DOTALL)

                    elif isinstance(self.selector, fireworks.Fireworks):
                        response = self.selector.responses.create(
                            model=self.selectormodel,
                            input=prompt,
                            max_output_tokens=8192,
                        )
                        content = response.output_text
                        match = re.search(r'\{.*?"similarity_matrix"\s*:\s*\[.*?\].*?\}', content, re.DOTALL)
                    if match:
                        break


           
           
            
                try:
                    obj = json_repair.loads(match.group(0))
                    sm = np.array(obj["similarity_matrix"])
                except Exception as e:
                    print("the model did not give the similarity matrix. returning a random cluster ")
                    print("OUR EXCEPTION , ", e)
                    print("obj  ", obj)
                    print("match  ", match)
                    print("content ", content)
                    rng = np.random.default_rng()
                    random_integers = [rng.integers(0, self.num_tasks, size=n)]
                    return random_integers
        
        
        # the logic is TO THE NEXT UNSOLVED TASK
        # 1) we select SOLVED tasks -- rows
        # 2) remove SOLVED tasks from columns


        # IT IS SERIOUS THAT BECAUSE OF THE SMALLER NUMBER OF PROMPTS THAT YOU APPEND,
        # YOU MAY GET WORSE THAN OTHERWISE RESULTS
    

        keep = np.array([not solved for solved in self.solved])
        sm = sm[np.ix_(~keep, keep)]


    


        # vectorized row stats (faster than your loop)
        row_mins  = sm.min(axis=1)
        row_means = sm.mean(axis=1)

        minind  = row_mins.argmin()
        meanind = row_means.argmin()

        # pick which compressed index to cluster around
        clustind = minind if row_mins[minind] < row_means[meanind] * p else meanind

    
        # get top-10 nearest unsolved tasks (in original task space)
        

        nearest = deque(np.where(keep)[0][sm[clustind].argsort()[:n-1]])
        clustind = np.where(~keep)[0][clustind]
        nearest.appendleft(clustind)
        return np.array(nearest)


    def write_code(self, prompt, task):
        prompt = f"""You are Guido van Rossum, a genius coder. Write a code for the following task, that defines the transformation: {task}. The transformation rule is delimited by 

        ========== 
        TRANSFORMATION RULE: 
        #here is the transformation rule
        ==========
        in the description below. YOU SHOULD READ the full description including any critiques and solved similar tasks before coding WHETHER YOU FIND THE delimiter or not.
        The description of the task, that is, the transformation and maybe the critique of the previous solutions, are as follows: """ + prompt + """. Your task is to write 
        the code, that is, the def transform(grid): function, maybe the comments, and nothing else. 
        Implement the transformation in code.\n You should write a function called `transform` which takes a single argument, the input grid as `list[list[int]]`, and returns the transformed grid (also as list[list[int]]`). You should make sure that you implement a version of the transformation which works in general (for inputs which have the same properties as the example inputs .\n Don't write tests in your python code, just output the transform function.\n
        Write your code in triple backticks (```python and then ```). """
        logging.info(f"=====================================================")
        logging.info(f"Task {task} description that the coder gets: {prompt}")
        content = ''
        while not content:
            try:
                if isinstance(self.coder, anthropic.Anthropic):
                    response = self.coder.messages.create(
                        model=self.codermodel,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=2048,
                    )
                    content = response.content[0].text
                elif isinstance(self.coder, openai.OpenAI):
                    response = self.coder.responses.create(
                        model=self.codermodel,
                        input=prompt,
                        max_output_tokens=2048,
                    )
                    content = response.output_text
                elif isinstance(self.coder, fireworks.Fireworks):
                    response = self.coder.responses.create(
                        model=self.codermodel,
                        input=prompt,
                        max_output_tokens=2048,
                    )
                    content = response.output_text
                if content:
                    #time.sleep(2)
                    logging.info(f"*****************************************************")

                    logging.info(f"code written: {content}")
                    logging.info(f"=====================================================")

                    return content
            except Exception as e:
                print("Error in call_coder:", e)   
        #time.sleep(2)
        logging.info(f"*****************************************************")

        logging.info(f"code written: {content}")

        logging.info(f"=====================================================")
        return content



    def run_code(self, code, task):
        #code = re.sub(r'```python\s*', '', code)
        #code = re.sub(r'```\s*', '', code)
        match = re.search(r'```python\s*(.*?)```', code, re.DOTALL)
        if match:
            code = match.group(1)
        else:
            #return [None] * len(task["train"])
            return [None] * len(task.train)

        namespace = {"np": np}
        try:
            exec(code, namespace)
        except Exception:
            #return [None] * len(task["train"])
            return [None] * len(task.train)
        outputs = []
        #for pair in task["train"]:
        for pair in task.train:
            try:
                #out = namespace["transform"](pair["input"])
                out = namespace["transform"](pair.input)
            except Exception:
                out = None
            outputs.append(out)
        return outputs

    def parse_output(self, output, task):
        #pairs = task["train"]
        pairs = task.train
        #correct = sum(out == pair["output"] for out, pair in zip(output, pairs) if out is not None)
        correct = sum(out == pair.output for out, pair in zip(output, pairs) if out is not None)
        return correct / len(pairs)
    
    
    def get_tasks(self):
        all_tasks = self.build_challenges_v2(Path(self.taskdir))
       
        
        taskids = list(all_tasks.keys())[:self.num_tasks]
        tasks = {k: all_tasks[k] for k in taskids}
        
        formatted_text = []
        formatted_blocks = []
        jsons = []
        for challenge in tasks.values():
            blocks = content_from_challenge(
                challenge=challenge,
                include_diffs=True,
                include_image=True,   # jetzt mit Bildern
                use_ascii=True,
                use_array=True,
            )
            text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
            formatted_text.append(text)
            formatted_blocks.append(blocks)
            jsons.append(challenge)
        
        return tasks, formatted_text, formatted_blocks, taskids, jsons
        
        
        #j  = 0
        #for fname in sorted(os.listdir(self.taskdir)):
        #    if fname.endswith(".json"):
        #        with open(os.path.join(self.taskdir, fname)) as f:
        #            tasks.append(json.load(f))
        #        taskids.append(fname.removesuffix(".json"))
        #        j += 1
        #        if j == self.num_tasks:
        #            break
        # return tasks, formatted, taskids

    

    def run(self):
        tasks, formatted, formatted_blocks, taskids, jsons = self.get_tasks()
        print("got tasks ", len(tasks))
        print("TASK IDS ", taskids)
        logging.info(f"tasks formatted : {formatted}")
        taskprompts = self.write_description(formatted, formatted_blocks, jsons)
        retry = {}
        succeeded = {}
        #for idx, (task, prompt, taskid) in enumerate(zip(tasks, taskprompts, taskids)):
        for idx, (task, fmt, fb, prompt, taskid, json_task) in enumerate(zip(tasks.values(), formatted, formatted_blocks, taskprompts, taskids, jsons)):
            #print("the prompt is ", prompt)
            code = self.write_code(prompt, fmt)
            #print("the code that the machine has written: ")
            print("++++++++++++++++++++++++++++++++++++++++++++")
            print(code)
            print("++++++++++++++++++++++++++++++++++++++++++++")
            #print("RAW CODE:", repr(code[:200]))
            output = self.run_code(code, task)
            #print("the execution output: \n ", output)

            score = self.parse_output(output, task)
            print("THe score ", score)
            if score < 1:
                print("not solved")
                critique = self.write_self_critique(fmt, prompt, code, output, json_task)
                prompt += critique
                retry[idx] = (prompt, task, fmt, code, output, score, json_task, fb, critique)
            else:
                print("solved! ", idx)
                rule = self.extract_rule(prompt)
                succeeded[idx] = (prompt, task, fmt, code, json_task, rule, fb)
                self.solved[idx] = True
        n_solved = np.sum(self.solved)
        print("solved total: ", n_solved)
        if n_solved > 0:
            idxs = self.select_cluster(taskprompts, formatted)
            newsolves = True
        else:
            idxs =  np.random.randint(0, self.num_tasks, size=n)
            newsolves = False
        i  = 0
        while (i < self.num_retries):
            
            for idx in idxs[1:]:
                if idx not in retry.keys():
                    continue
                prompt = retry[idx][0]
                task = retry[idx][1]
                fmt = retry[idx][2] 
                json_task = retry[idx][6]
                fb = retry[idx][7]
                critique = retry[idx][8]
                """
                if newsolves:
                    #prompt += "Previously, you have succuessfully solved a similar task " +  json.dumps(succeeded[idxs[0]][2])
                    #prompt += "The description of this task was as follows: " +  json.dumps(succeeded[idxs[0]][0])
                    #prompt += "The code you have written for that task was as follows: " +  json.dumps(succeeded[idxs[0]][3])
                    prompt += "Previously, you have succuessfully solved a similar task " +  succeeded[idxs[0]][2]
                    prompt += "The description of this task was as follows: " +  succeeded[idxs[0]][5]
                    prompt += "The code you have written for that task was as follows: " +  succeeded[idxs[0]][3]
                """
                prompt = self.re_describe(fmt, fb, json_task, critique, succeeded[idxs[0]][5], succeeded[idxs[0]][3])
                code = self.write_code(prompt, fmt)
                #print(" DAS KODE SCHRIEBT DURCH NOCH EIN VERSUCHE ", code)
                output = self.run_code(code, task)
                score = self.parse_output(output, task)
                if score < 1:
                    critique = self.write_self_critique(fmt, prompt, code, output, json_task)
                    prompt += critique
                    retry[idx] = (prompt, task, fmt, code, output, score, json_task, fb, critique)
                    taskprompts[idx] = prompt
                    print("pas résolue idx=", idx)
                else:
                    rule = self.extract_rule(prompt)
                    succeeded[idx] = (prompt, task, fmt, code, json_task, rule, fb)
                    self.solved[idx] = True
                    print("résolue avec reussite idx=", idx)
            if np.sum(self.solved) == self.num_tasks:
                break
            i += 1
            if np.sum(self.solved) > n_solved:
                idxs = self.select_cluster(taskprompts, formatted)
                print("le cluster neuf ",  idxs)
        
                newsolves = True
                n_solved = np.sum(self.solved)
            else:
                print("Rien etait resolu")
                if n_solved == 0:
                    idxs =  np.random.randint(0, self.num_tasks, size=n)
                    newsolves = False
                else:
                    continue

if __name__ == "__main__":
    orchestrator = Orchestrator("claude-haiku-4-5-20251001","claude-haiku-4-5-20251001", "hemens",writer_api, coder_api, selector_api ,40 )
    orchestrator.run()


                
            

        
        


            

        


        
                   

            
                
       
     
