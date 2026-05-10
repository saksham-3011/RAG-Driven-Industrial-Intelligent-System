import ollama

import warnings
warnings.filterwarnings("ignore")

class RAGEngine:

    def __init__(self, vector_manager, model="tinyllama"):

        self.vector_manager = vector_manager
        self.model = model

    def query(self, question):

        results = self.vector_manager.similarity_search(question, k=3)

        context = "\n\n".join([doc.page_content for doc in results])
        context = context[:1500]
        
        # prompt = f"""
        # You are an industrial maintenance expert.

        # STRICT RULES:
        # - If the answer is not in the context, say: "Not found in documentation"
        # - DO NOT use any outside knowledge
        # - DO NOT repeat the question.
        # - Do NOT add phrases like "Sure", "Here is the answer"
        # - Output ONLY the answer

        # Context:
        # {context[:800]}

        # Question:
        # {question}

        # Provide exactly 3 causes in this format:
        # "Cause: <short title>
        # Explanation: <2 lines>"
        # - Answer ONLY using the context.
        # """

        prompt = f"""
        You are an industrial maintenance expert.

        Use ONLY the information from the context below.

        Context:
        {context[:900]}

        Question:
        {question}

        Give a structured answer with:

        1. Main Causes
        2. Contributing Factors
        3. Recommended Actions

        Keep the answer clear, detailed, and based only on the context.
        Do not repeat the question.
        Do not add unnecessary phrases.
        """

        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )

        output = response["message"]["content"]

        # -------- CLEANING --------
        lines = output.split("\n")

        clean_lines = []
        for line in lines:
            if any(x in line.lower() for x in ["sure", "question:", "here", "according"]):
                continue
            clean_lines.append(line)

        clean_output = "\n".join(clean_lines).strip()

        return clean_output