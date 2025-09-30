```markdown
# Gemini AI

This notebook demonstrates how to use Google's Gemini and PaLM AI models to generate job role definitions based on provided job family, occupation, and ONET descriptions.

## Setup and Imports

First, we install the necessary library for interacting with Google's Generative AI.

```python
!pip install -q -U google-generativeai
```

Next, we import all the required libraries. This includes libraries for progress bars, data manipulation, regular expressions, asynchronous operations, web scraping, text formatting, and interacting with the Google Generative AI API. We also set up `nest_asyncio` for compatibility with asynchronous operations in certain environments.

```python
from tqdm import tqdm
import pandas as pd
import re
import asyncio
from bs4 import BeautifulSoup

import textwrap

import google.generativeai as genai

import json
import time
import asyncio
import nest_asyncio
tqdm.pandas()

# Used to securely store your API key
from google.colab import userdata

# PaLM model is a basic model
import google.generativeai as palm

# time and date functions
import datetime , pytz

def india_time():
    """Returns the current time in India's timezone."""
    return datetime.datetime.now(pytz.timezone('Asia/Kolkata')).strftime('%Y-%m-%d %H:%M:%S')
```

## API Key Configuration

Configure the Gemini API with your Google API key.

```python
# IMPORTANT: Replace with your actual API key.
# For security, it's recommended to use environment variables or a secrets manager.
GOOGLE_API_KEY = "AIzaSyBqa6scET0X-W4Pr1yn0zTpSCGMGi2iI6Y"
genai.configure(api_key=GOOGLE_API_KEY)
```

## PaLM Chat Model

We list available PaLM models that support content generation and configure the PaLM API.

```python
## PaLM Chat Model
for m in genai.list_models():
  if 'generateContent' in m.supported_generation_methods:
    # print(m.name)
    pass

### Insert PaLM API Key here
#@title Insert PaLM API Key here
# IMPORTANT: Replace with your actual API key.
palm.configure(api_key='AIzaSyBqa6scET0X-W4Pr1yn0zTpSCGMGi2iI6Y')
models = [m for m in palm.list_models() if 'generateText' in m.supported_generation_methods]
model_plam = models[0].name
```

### PaLM Chat Bot Function

This asynchronous function interacts with the PaLM model to generate job role definitions. It constructs a detailed prompt including the job role, family, occupation, and ONET description, along with a clear definition of what a job role definition should entail. The output is expected in JSON format.

```python
async def plam_bot(job_role,job_famly,job_occupation,job_description,id):
  """
  Generates a job role definition using the PaLM model.

  Args:
    job_role: The name of the job role.
    job_famly: The job family the role belongs to.
    job_occupation: The specific job occupation.
    job_description: The ONET description of the job.
    id: A unique identifier for the request.

  Returns:
    A tuple containing the model name, the generated response, and the ID.
    If an error occurs, returns "plam", "None", and the ID.
  """
  global model_plam , prompt , keys , bar
  try:
    query=f"""
    I will need your help in finding the Job role definition on the job role requested,
    I will be giving input on Job Family, Job Occupation, and ONET description for each requested job role for better understanding.
    I will also give context for the Job role definition.
    Job role Definition: "A job role definition is a comprehensive outline that defines the duties, responsibilities, and expectations associated with a specific position within an organization.
    It details the tasks and functions the job role entails in 5 to 6 sentences. This definition typically includes information on the required qualifications, skills, and experiences, as well as the key performance indicators and objectives tied to the role.”
    I have given a sample of the output required below, please provide all results in this manner.

    Example:
    'Job Role' : 'Data Analyst'
    'Description':'The role is responsible for analyzing data using statistical techniques, implementing and maintaining databases, gathering data from primary and secondary sources, and identifying, analyzing, and interpreting trends from the data. The role manages master data, including creation, updates, and deletion.
     The role assists in the creation of reports and analyses. The role involves working with and overseeing the reporting environment, which encompasses data sources, security, and metadata. The role supports the data warehouse in identifying and revising reporting requirements. The role generates reports from single or multiple systems.
      The role evaluates and updates source production systems. The role creates reports derived from individual or multiple systems. The role manages efforts to advance initiatives that support data integrity and standardization.'
    Can you give Job role definition for following role'

    “Job role: {job_role}
    Job Family: {job_famly}
    Job Occupation: {job_occupation}
    ONET Description: {job_description}”

    Note: Definition need to be very clear like mentioned in example and do not give any explanation, responsibilities, qualification separately just need a 5 to 6 lines of definition for the job role like in example and you should cover all the key points under mentioned job role.”
    can you return output json formate use these keys job_role,role_definition
    """

    completion = palm.generate_text(
        model=model_plam,
        prompt=query,
        temperature=0,
        # The maximum length of the response
        max_output_tokens=500,
        )
    response = completion.result

    # bar.update(1) # Uncomment if you have a progress bar instance initialized
    return "plam",response,id
  except Exception as e:
    print(f"Error in plam_bot for ID {id}: {e}")
    # bar.update(1) # Uncomment if you have a progress bar instance initialized
    return "plam","None",id
```

### Chat Bot Gemini Function

This asynchronous function uses the Gemini Pro model. It constructs a similar prompt as the PaLM bot. If the Gemini model's response indicates a valid JSON structure (contains `"job_role"`), it returns the Gemini output. Otherwise, it falls back to using the `plam_bot` function. Error handling is included to retry with the PaLM model.

```python
async def gemini_bot(job_role,job_famly,job_occupation,job_description,id):
  """
  Generates a job role definition using the Gemini Pro model, with a fallback to PaLM.

  Args:
    job_role: The name of the job role.
    job_famly: The job family the role belongs to.
    job_occupation: The specific job occupation.
    job_description: The ONET description of the job.
    id: A unique identifier for the request.

  Returns:
    A tuple containing the model name, the generated response, and the ID.
    If an error occurs, it attempts to use the plam_bot.
  """
  global model_plam , prompt , keys , bar
  try:
    model = genai.GenerativeModel('gemini-pro')

    query=f"""
    I will need your help in finding the Job role definition on the job role requested,
    I will be giving input on Job Family, Job Occupation, and ONET description for each requested job role for better understanding.
    I will also give context for the Job role definition.
    Job role Definition: "A job role definition is a comprehensive outline that defines the duties, responsibilities, and expectations associated with a specific position within an organization.
    It details the tasks and functions the job role entails in 5 to 6 sentences. This definition typically includes information on the required qualifications, skills, and experiences, as well as the key performance indicators and objectives tied to the role.”
    I have given a sample of the output required below, please provide all results in this manner.

    Example:
    'Job Role' : 'Data Analyst'
    'Description':'The role is responsible for analyzing data using statistical techniques, implementing and maintaining databases, gathering data from primary and secondary sources, and identifying, analyzing, and interpreting trends from the data. The role manages master data, including creation, updates, and deletion.
     The role assists in the creation of reports and analyses. The role involves working with and overseeing the reporting environment, which encompasses data sources, security, and metadata. The role supports the data warehouse in identifying and revising reporting requirements. The role generates reports from single or multiple systems.
      The role evaluates and updates source production systems. The role creates reports derived from individual or multiple systems. The role manages efforts to advance initiatives that support data integrity and standardization.'
    Can you give Job role definition for following role'

    “Job role: {job_role}
    Job Family: {job_famly}
    Job Occupation: {job_occupation}
    ONET Description: {job_description}”

    Note: Definition need to be very clear like mentioned in example and do not give any explanation, responsibilities, qualification separately just need a 5 to 6 lines of definition for the job role like in example and you should cover all the key points under mentioned job role.”
    can you return output json formate use these keys job_role,role_definition
    """

    response = model.generate_content(query)
    res_text=str(response.text)

    # Check if the response is likely valid JSON with the expected keys
    if ('"job_role' in res_text.lower() and '"role_definition' in res_text.lower()):
      # bar.update(1) # Uncomment if you have a progress bar instance initialized
      return "gemini",res_text,id
    else:
      print(f"Gemini response not in expected format for ID {id}. Falling back to PaLM.")
      return await plam_bot(job_role,job_famly,job_occupation,job_description,id)
  except Exception as e:
      print(f"Error in gemini_bot for ID {id}: {e}. Falling back to PaLM.")
      time.sleep(2) # Add a small delay before retrying
      return await plam_bot(job_role,job_famly,job_occupation,job_description,id)
```

```python
# Example of how to call the gemini_bot function (commented out)
# await gemini_bot(input, 0)
```

## File Loading

This section loads the input data from an Excel file. It assumes the file path is accessible (e.g., on Google Drive). A unique `id` column is added to each row.

```python
# Ensure you have mounted your Google Drive if running in Colab
# from google.colab import drive
# drive.mount('/content/drive')

input_df = pd.read_excel("/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/Role Definition Request 13-08-2024.xlsx")
input_df['id'] = range(len(input_df))
```

### Data Inspection

Displays the shape of the input DataFrame and its column names.

```python
input_df.shape, (input_df.columns)
```

## Compile Operations

This part prepares the data for processing by the AI models. It creates a list of job details to be fed into the bots.

```python
test_input_df = input_df[0:] # Select a subset or the whole DataFrame

# Create a list of lists, where each inner list contains job details and an ID
zip_list = ((test_input_df[['Job Role', 'Job Family', 'Job Occupation', 'ONET Description', 'id']].values.tolist()))

print(f"Input Length : {len(zip_list)}")
```

### JSON Parsing Utilities

These functions are crucial for cleaning and parsing the JSON-like output received from the AI models. They handle potential formatting issues and ensure the data is converted into a structured format.

```python
import json
import re

def normalize_json_string(json_string):
    """
    Normalizes and cleans a JSON-like string to make it parsable by json.loads.
    Handles single quotes, extra whitespace, and malformed delimiters.
    """
    # Remove leading/trailing whitespace and newlines
    json_string = json_string.strip()

    # Replace single quotes with double quotes, being careful about escaped quotes
    json_string = re.sub(r"(?<!\\)'", '"', json_string)

    # Remove newlines and extra spaces within the string
    json_string = re.sub(r'\s+', ' ', json_string)

    # Fix issues with improper hyphens or delimiters that might break JSON parsing
    json_string = re.sub(r'(-+)', '-', json_string)

    # Handle cases where lists or dictionaries are not properly formatted around their elements
    json_string = re.sub(r'(\[\s*)\{', '[{', json_string)
    json_string = re.sub(r'\}\s*(\])', '}]', json_string)

    # Remove unnecessary characters and ensure proper JSON format, especially trailing commas
    json_string = re.sub(r',\s*}', '}', json_string)
    json_string = re.sub(r',\s*]', ']', json_string)

    # Handle misplaced commas before closing braces/brackets
    json_string = re.sub(r'\s*,\s*([}\]])', r'\1', json_string)

    return json_string

def lowercase_keys(d):
    """
    Recursively converts all dictionary keys to lowercase.
    This helps in standardizing the keys from the AI output.
    """
    if isinstance(d, dict):
        return {k.lower(): lowercase_keys(v) for k, v in d.items()}
    elif isinstance(d, list):
        return [lowercase_keys(i) for i in d]
    else:
        return d

def extract_json(id, content):
    """
    Extracts and parses JSON data from a string, normalizes it, and adds an ID.
    Handles potential errors during JSON parsing.
    """
    try:
        # Attempt to find JSON content starting with '[' or '{'
        start_idx = content.find('[')
        end_idx = content.rfind(']') + 1
        if start_idx == -1 or end_idx == -1: # If not a list, try dictionary
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx == -1 or end_idx == -1:
                raise ValueError("No JSON-like content found in the input")

        json_data = content[start_idx:end_idx]

        # Normalize and clean the JSON string
        normalized_json_data = normalize_json_string(json_data)

        # Try to parse the cleaned JSON string
        dic_set = json.loads(normalized_json_data)

        # If the parsed data is a single dictionary, wrap it in a list
        if isinstance(dic_set, dict):
            dic_set = [dic_set]

        # Add the provided ID to each dictionary and convert keys to lowercase
        dic_set = [lowercase_keys({**item, 'id': id}) for item in dic_set]

        return dic_set

    except json.JSONDecodeError as e:
        print(f"JSON decoding error occurred for ID {id}: {e}")
        return [{'id': id}] # Return a placeholder if parsing fails
    except ValueError as e:
        print(f"ValueError: {e} for ID {id}")
        return [{'id': id}]
    except Exception as e:
        print(f"An unexpected error occurred during JSON extraction for ID {id}: {e}")
        return [{'id': id}]
```

## Processing and Output Generation

This section orchestrates the AI calls, processes their responses, and saves the results.

```python
main_result = [] # Initialize a list to store results from AI calls
```

### Update Functions and Saving Results

This function takes the raw results from the AI bots, processes them using `extract_json`, merges them with the original input, and saves them to an Excel file.

```python
def update_funtions(result_data):
      """
      Processes raw AI results, extracts JSON, merges with input data,
      and saves to an Excel file.
      """
      # Convert the raw results into a DataFrame
      test_harvest_data = pd.DataFrame(result_data, columns=['model', 'responce', 'id'])

      # Extract and parse JSON from the 'responce' column
      result = [extract_json(id, str(cont)) for id, cont in zip(test_harvest_data['id'], test_harvest_data['responce'])]
      result_df = pd.json_normalize(result) # Flatten the list of dictionaries

      # Merge the extracted JSON data with the raw AI responses
      out_df = pd.merge(test_harvest_data, result_df, on='id', how='left')

      # Merge the processed data with the original input DataFrame
      final_df = pd.merge(input_df, out_df, on="id", how="left")

      # Save the intermediate results to an Excel file
      # Ensure the directory exists
      try:
          final_df.to_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/{temp_out_file}")
          print(f"Intermediate results saved to {temp_out_file}")
      except Exception as e:
          print(f"Error saving intermediate file: {e}")

```

### Main Execution Loop

This loop iterates through the prepared job details, calls the `gemini_bot` for each, collects the results, and periodically saves intermediate outputs.

```python
# Define the temporary output file name with a timestamp
temp_out_file = f"Generated Output File - Gemini AI Report ({india_time()}).xlsx"
global bar
bar = tqdm(total=len(zip_list), desc="Processing Job Roles") # Initialize progress bar

# Process each job role
for i in zip_list:
    try:
        data = await gemini_bot(i[0], i[1], i[2], i[3], i[4])
        main_result.append(data)
        bar.update(1)

        # Save intermediate results every 20 records
        if len(main_result) % 20 == 0:
            print(f"{len(main_result)} records processed. Storing intermediate data in Drive...")
            update_funtions(main_result)
    except Exception as e:
        print(f"Error processing item {i[4]}: {e}")
        # Optionally append a placeholder for failed items
        main_result.append(("error", "processing failed", i[4]))
        bar.update(1)

# Ensure all results are saved at the end
print("All items processed. Saving final results...")
update_funtions(main_result)
bar.close() # Close the progress bar
```

```python
# This cell contains commented-out code for saving results, likely for debugging or alternative saving strategies.
# test_harvest_data.to_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/2k (1) Loop Raw Data Output for Job Role Definitions using Gemini AI 13-08-2024.xlsx")
```

```python
# This cell also contains commented-out code for saving final output, potentially for a different workflow.
# final_df.to_excel(f"/content/drive/MyDrive/Company Projects/Company_Classification_B2B_B2C_Email_Marketing/datas/2.5k-3k Final_out_for_chatbot_result_{date_time()}.xlsx")
```

#### Concat

This section demonstrates how to consolidate results from multiple intermediate files.

```python
# List of raw file names to be concatenated
raw_file_names = [
    "2k Loop Raw Data Output for Job Role Definitions using Gemini AI 13-08-2024.xlsx",
    "2k (1) Loop Raw Data Output for Job Role Definitions using Gemini AI 13-08-2024.xlsx",
    "0-500 Loop Raw Data Output for Job Role Definitions using Gemini AI 13-08-2024.xlsx"
]

raw_dfs_list = []
# Load each raw file into a DataFrame
for i in raw_file_names:
  try:
    df = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/{i}").rename(columns={'refer_id':'id'})
    raw_dfs_list.append(df)
  except FileNotFoundError:
    print(f"File not found: {i}. Skipping.")
  except Exception as e:
    print(f"Error loading {i}: {e}. Skipping.")

# Concatenate all loaded DataFrames
if raw_dfs_list:
    dfs = pd.concat(raw_dfs_list, axis=0)
    # Select relevant columns
    dfs = dfs[['model', 'responce', 'id']]

    # Process the concatenated data to extract JSON
    result = [extract_json(id, str(cont)) for id, cont in zip(dfs['id'], dfs['responce'])]
    result_df = pd.json_normalize(result)

    # Merge with the original response data
    final_df = pd.merge(dfs, result_df, on="id", how="left")
else:
    print("No raw files were loaded successfully. Skipping concatenation.")

```

```python
# Helper function to standardize keys in the 'responce' column
def replace_text(inp):
  """Replaces common variations of 'job_role' and 'role_definition' keys with standardized names."""
  if pd.isna(inp):
    return inp
  for i,j in zip(['job_role','Job_role', 'Role_Definition', 'job_Role'],['role_definition','Role_definition','related_job_titles','job_definition']):
    inp = inp.replace(i,'job_role').replace(j,'role_definition')
  return inp

# Load individual files again to apply the text replacement before concatenating
pdf1 = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/{raw_file_names[0]}")
pdf2 = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/{raw_file_names[1]}")
pdf3 = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/{raw_file_names[2]}")

# Apply the text replacement to the 'responce' column of each DataFrame
pdf1['responce'] = pdf1['responce'].apply(replace_text)
pdf2['responce'] = pdf2['responce'].apply(replace_text)
pdf3['responce'] = pdf3['responce'].apply(replace_text)

# Concatenate the processed DataFrames
dfs = pd.concat([pdf1,pdf2,pdf3],axis=0)

# Re-process the concatenated data to extract JSON after text replacement
result  = [extract_json(id,str(cont)) for id,cont in zip(dfs['id'],dfs['responce'])]
result_df = pd.json_normalize(result)

# Merge the processed responses with the original data
collecty_df=pd.merge(dfs,result_df,on="id",how="left")
```

```python
# Filter for rows where 'job_role' was successfully extracted
final_dffind = collecty_df[collecty_df['job_role'].notna()]

# Merge with the original input data to get full details
final_dffind0 = pd.merge(final_dffind,input_df,on='id',how="left")

# Concatenate the successfully processed rows with any rows that might not have had a job_role extracted
final_mdf = pd.concat([final_df,final_dffind0],axis=0)

# Select and order the final columns for the output
final_mdf = final_mdf[['id','Job Role', 'Job Family', 'Job Occupation', 'ONET Description',
       'model', 'responce', 'job_role', 'role_definition']]
```

```python
# Helper function to get current date and time for file naming
def date_time():
  return time.strftime("%d-%m-%Y_%H-%M-%S")
```

```python
# Save the final consolidated and processed DataFrame to an Excel file
final_mdf.to_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/1.2k Final_out_for_chatbot_result_{date_time()}.xlsx")
```

```python
# This cell is empty, likely a placeholder or for future use.
```
```

---

```markdown
# Gemini AI Integration for Job Role Validation

This document outlines the process of using Google's Gemini and PaLM AI models to validate and refine job roles based on provided skills. It details the setup, model interaction, data processing, and concatenation of results.

## Setup and Initialization

First, we install the necessary libraries and configure the Google Generative AI client.

```python
!pip install -q -U google-generativeai
```

```python
from tqdm import tqdm
import pandas as pd
import re
import asyncio
from bs4 import BeautifulSoup

import textwrap

import google.generativeai as genai

import json
import time
import asyncio
import nest_asyncio
tqdm.pandas()

# Used to securely store your API key
# from google.colab import userdata # Uncomment if using Google Colab for secure key storage

# plam model is basic model
import google.generativeai as palm
```

We configure the Gemini API key.

```python
# It's recommended to use environment variables or a secure vault for API keys.
# For demonstration purposes, the key is included directly.
GOOGLE_API_KEY = "AIzaSyCtAbDkzRriw2rWHRVxbHDwSbskqkvzU6A"
genai.configure(api_key=GOOGLE_API_KEY)
```

## PaLM Chat Model Configuration

We list available PaLM models and select one for text generation.

```python
## Plam Chat Model
for m in genai.list_models():
  if 'generateContent' in m.supported_generation_methods:
    # print(m.name) # Uncomment to see available models
    pass

### Insert PaLM API Key here
#@title Insert PaLM API Key here
palm.configure(api_key='AIzaSyCtAbDkzRriw2rWHRVxbHDwSbskqkvzU6A')
models = [m for m in palm.list_models() if 'generateText' in m.supported_generation_methods]
model_plam = models[0].name
```

## AI Model Functions

### PaLM Chat Bot Function

This asynchronous function interacts with the PaLM model to validate job roles based on a given skill.

```python
async def plam_bot(skill,job_role,id):
  global model_plam , prompt , keys , bar
  try:
    query=f"""
    Hey Gemini,
      Your an industry expert.I have a skill mapped with different Job roles.
      Can you validate the mapped job roles and give me the most accurate Job roles for the given skill.
      Note: The output should be only the corrected job roles and should not give any explanation there.
      Skill: {skill}
      Job Role: {job_role}

      can you return json format use 'role' these key of job roles.
    """

    completion = palm.generate_text(
        model=model_plam,
        prompt=query,
        temperature=0,
        # The maximum length of the response
        max_output_tokens=500,
        )
    response = completion.result

    # bar.update(1) # Uncomment if using tqdm for progress tracking
    return "plam",response,id
  except:
    # bar.update(1) # Uncomment if using tqdm for progress tracking
    return "plam","None",id
```

### Gemini Chat Bot Function

This asynchronous function first attempts to use the Gemini Pro model. If the response is not in the expected format, it falls back to the PaLM bot.

```python
async def gemini_bot(skill,job_role,id):
  global model_plam , prompt , keys , bar
  try:
    model = genai.GenerativeModel('gemini-pro')

    query=f"""
    Hey Gemini,
      Your an industry expert.I have a skill mapped with different Job roles.
      Can you validate the mapped job roles and give me the most accurate Job roles for the given skill.
      Note: The output should be only the corrected job roles and should not give any explanation there.
      Skill: {skill}
      Job Role: {job_role}

      can you return json format use 'role' these key of job roles.
    """

    response = model.generate_content(query)
    res_text=str(response.text)

    if ('"role' in res_text.lower()):
      # bar.update(1) # Uncomment if using tqdm for progress tracking
      return "gemini",res_text,id
    else:
      return await plam_bot(skill,job_role,id)
  except:
      time.sleep(2) # Wait for 2 seconds before retrying with PaLM
      return await plam_bot(skill,job_role,id)
```

The following line is commented out as it was likely used for interactive testing.

```python
# await gemini_bot(input,0)
```

## Data Loading and Processing

### File Load

The script loads an Excel file containing skills and job roles.

```python
input_df=pd.read_excel("/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/checking_6k Final Job Role Mapping Based on skill using Gemini Ai Output file_26-07-2024_07.xlsx")
input_df['id']=range(len(input_df))
```

We then check the shape and columns of the loaded DataFrame.

```python
input_df.shape,(input_df.columns)
```

A subset of the DataFrame is created for processing, specifically rows where 'relevant_roles' is null.

```python
test_input_df = input_df[input_df['relevant_roles'].isna()]
```

### Compile Operations

The data is prepared for batch processing.

```python
zip_list = list(zip(test_input_df['Skills'],test_input_df['Job role'],test_input_df['id']))

batch_size = 2
batches = [zip_list[i:i+batch_size] for i in range(0, len(zip_list), batch_size)]

print(f"Input Length : {len(zip_list)}")
```

An empty list is initialized to store the results.

```python
main_result = []
```

The script iterates through the `zip_list`, calling the `gemini_bot` function for each item. Results are collected, and the DataFrame is periodically saved.

```python
global bar
bar = tqdm(total=len(zip_list))
for i in zip_list:
    data = await gemini_bot(i[0],i[1],i[2])
    main_result.append(data)
    bar.update(1)
    if len(main_result)%50==0:
      print(len(main_result),'- Complted Data have Stored In Drive')
      test_harvest_data=pd.DataFrame(main_result,columns=['model','responce','id'])
      test_harvest_data.to_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/miss out 6k Loop Raw Data Final out for chatbot result.xlsx")

print(len(main_result),'- Complted Data have Stored In Drive')
test_harvest_data=pd.DataFrame(main_result,columns=['model','responce','id'])
test_harvest_data.to_excel(f"/content/drive/MyDrive/Company Projects/Skills and Job Roles Mapping/datas/miss out 6k Loop Raw Data Final out for chatbot result.xlsx")
bar.close()
```

The final results are stored in `test_harvest_data`.

```python
test_harvest_data=pd.DataFrame(main_result,columns=['model','responce','id'])
```

This line appears to be a modulo operation for testing purposes.

```python
150%50
```

The `test_harvest_data` DataFrame is displayed.

```python
test_harvest_data
```

## Response Parsing

Helper functions are defined to extract structured data (JSON) from the AI model's responses.

```python
async def detail_find(id,cont):
      try:
          key_value_pattern = r'"([^"]+)":\s*"([^"]+)"'
          # Find all key-value pairs
          key_value_pairs = re.findall(key_value_pattern, cont)
          # Convert list of tuples to dictionary
          data = dict(key_value_pairs)
          data['id']=id

          return data
      except:
          return {'id':id}

def extract_json(id,content):
        content = str(content)
        try:
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            json_data = content[start_idx:end_idx]
            # Safely evaluate the string as a Python literal, replacing "roles" with "role" if necessary for compatibility
            dic_set = eval(json_data.strip().replace("roles", 'role'))
            dic_set['id'] = id

            return dic_set
        except:
            return {'id':id}
```

The extracted JSON data is converted into a DataFrame and merged with the original data.

```python
result  = [extract_json(id,str(cont)) for id,cont in zip(test_harvest_data['id'],test_harvest_data['responce'])]

result_df = pd.json_normalize(result)

out_df = pd.merge(test_harvest_data,result_df,on='id',how='left')

final_df=pd.merge(test_input_df,out_df,on="id",how="left")
```

A specific entry from the `final_df` is accessed.

```python
final_df[final_df['role'].notna()]['role'][9]
```

The skills and job roles from `final_df` are extracted.

```python
final_df[['Skills',"Job role"]].values
```

The columns of `final_df` are displayed.

```python
final_df.columns
```

A utility function to get the current date and time is defined.

```python
def date_time():
  return time.strftime("%d-%m-%Y_%H-%M-%S")
```

A function to join list elements into a string is defined.

```python
def join_list_text(text):
    if isinstance(text, list):return '; '.join(text)
    try:
      cont_type = eval(str(text))
      if isinstance(cont_type, list):return '; '.join(cont_type)
      else:return text
    except:
      return text
```

The following line is commented out, suggesting it was for saving the `final_df` at some point.

```python
# final_df.to_excel(f"/content/drive/MyDrive/Company Projects/Company_Classification_B2B_B2C_Email_Marketing/datas/2.5k-3k Final_out_for_chatbot_result_{date_time()}.xlsx")
```

## Test with Other Models (g4f)

This section demonstrates how to use the `g4f` library to interact with other models like GPT-3.5 Turbo.

### Install `g4f` and `curl_cffi`

```python
pip install -U g4f
```

```python
!pip install curl_cffi
```

```python
from g4f.client import Client

client = Client()
```

### Test GPT-3.5 Turbo

A sample request is made to the `gpt-3.5-turbo` model.

```python
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": "can you explain this model 'gpt-3.5-turbo'"}])
print(response.choices[0].message.content)
```

## Concat: Merging Multiple Files

This section outlines the process of loading and concatenating multiple Excel files.

```python
raw_file_names = [
    "Loop Raw Data 11.6k-12k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 11k-11.3k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 11.3k-11.6k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 3.5k-4k 2 Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 4k-4.5k 2 Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 4.5k-5k 2 Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 3.5k-4k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 4.5k-5k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 4k-4.5k Final_out_for_chatbot_result_.xlsx",
    "Loop Raw Data 2.5k-3k Final_out_for_chatbot_result_500.xlsx",
    ]
file_name = [
    "3k-3.5k Final_out_for_chatbot_result_18-07-2024_07-35-41.xlsx",
    "2k-2.5k Final_out_for_chatbot_result_18-07-2024_05-40-31.xlsx",
    "1k-1.5k Final_out_for_chatbot_result_17-07-2024_11-31-30.xlsx"
]
```

Loading raw files into a list of DataFrames.

```python
raw_dfs_list = []
for i in raw_file_names:
  df = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Company_Classification_B2B_B2C_Email_Marketing/datas/{i}")
  raw_dfs_list.append(df)
```

Loading other files into a list of DataFrames.

```python
dfs_list = []
for i in file_name:
  ndf = pd.read_excel(f"/content/drive/MyDrive/Company Projects/Company_Classification_B2B_B2C_Email_Marketing/datas/{i}")
  dfs_list.append(ndf)
```

Concatenating the lists of DataFrames.

```python
raw_dfs = pd.concat(raw_dfs_list,axis=0)
dfs = pd.concat(dfs_list,axis=0)
```

Processing the concatenated raw DataFrame to extract JSON.

```python
rwa_resul = raw_dfs[['id','responce',]].progress_apply(lambda x: extract_json(x[0],x[1]),axis=1)
```

Normalizing the extracted JSON results.

```python
rwa_resul_df = pd.json_normalize(rwa_resul)
```

The length of the normalized results is printed.

```python
len(rwa_resul_df)
```

Merging the processed results with the raw DataFrame.

```python
fin_raw_df = pd.merge(raw_dfs,rwa_resul_df,on='id',how='left')
```

Dropping duplicate entries based on 'id'.

```python
fin_raw_df = fin_raw_df.drop_duplicates('id')
```

Merging the input DataFrame with the processed raw DataFrame.

```python
fin_raw_mdf = pd.merge(input_df,fin_raw_df,on='id',how='inner')
```

Concatenating the final merged DataFrame with the `dfs` DataFrame.

```python
final_df = pd.concat([fin_raw_mdf,dfs],axis=0)
```

The final combined DataFrame is saved to an Excel file.

```python
final_df.to_excel(f"/content/drive/MyDrive/Company Projects/Company_Classification_B2B_B2C_Email_Marketing/datas/01 Company_Classification_B2B_B2C_Email_Marketing Output File {date_time()}.xlsx")
```

This line appears to be a sum for calculation or verification purposes.

```python
4487+7000+500
```
```