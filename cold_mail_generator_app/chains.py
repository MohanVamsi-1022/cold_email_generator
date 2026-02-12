import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()

class Chain:
    def __init__(self):
        self.llm = ChatGroq(temperature=0,groq_api_key =os.getenv("groq_api_key"),model = "llama-3.3-70b-versatile")
    def extract_jobs(self,cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}
            ### INSTRUCTION:
            The scraped text is from the career's page of a website.
            Your job is to extract the job postings and return them in JSON format containing
            the following keys: 'role', 'experience', 'skills', and 'description'.
            Only return a valid JSON.
            ### VALID JSON (NO PREAMBLE)
            """
        )
        chain_extract = prompt_extract | self.llm
        res  = chain_extract.invoke(input ={"page_data": cleaned_text})
        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException("Context too big. Unable to parse jobs.")
        return res if isinstance(res, list) else [res]
    
    def write_mail(self,job,links):
        prompt_email = PromptTemplate.from_template(
            """
            ### JOB DESCRIPTION:
            {job_description}

            ### INSTRUCTION:
            You are I. Mohanvamsi, a B.Tech student at IIT Palakkad, actively looking for internship and interview opportunities.

            Write a brief, sincere, and confident email showing interest in the job. Mention your IIT background, willingness to learn, and enthusiasm to contribute.

            Naturally include 1–3 portfolio links, each with a quick note on what skills or tools they showcase.

            Use this list of links and related skills: {link_list}

            Keep it short, warm, and professional. Don’t include preambles or formatting instructions.

            ### EMAIL (NO PREAMBLE): mohanvamsiimmdisetti@gmail.com

            """
        )

        chain_email = prompt_email | self.llm
        res = chain_email.invoke({"job_description": str(job), "link_list": links})
        return res.content


if __name__ == "__main__":
    print(os.getenv("groq_api_key"))
  