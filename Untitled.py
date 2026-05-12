

import math
import collections
import re


# # Defining skills_aliases dictionaries

# In[2]:


SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android",
    "firebase": "firebase",
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}


# # Define the resume dataset

# In[3]:


resume_dataset = [
    {"id": "01", "name": "Arjun Sharma", "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer", "skills": "python, R, statistics, ML, regression, clustering, Power-BI"},
]


# # Define the job description dataset

# In[4]:


job_description_dataset = [
    {"id": "JD-1", "company": "Kakao", "role": "ML Engineer", "required_skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "SQL", "Data Visualization"]},
    {"id": "JD-2", "company": "Naver", "role": "Backend Engineer", "required_skills": ["Java", "Spring Boot", "MySQL", "PostgreSQL", "Microservices", "Docker", "Kubernetes"]},
    {"id": "JD-3", "company": "Line", "role": "Frontend Engineer", "required_skills": ["JavaScript", "React", "Vue", "TypeScript", "REST API", "HTML/CSS"]},
]


# # Normalizing Skills

# In[5]:


def normalize_skills(skills):
    # Split raw skill strings using commas
    skills = skills.split(", ")
    
    # Convert every token to lowercase
    skills = [skill.lower() for skill in skills]
    
    # Apply SKILL_ALIASES
    skills = [SKILL_ALIASES.get(skill, skill) for skill in skills]
    
    # Discard tokens not present in the alias map
    skills = [skill for skill in skills if skill in SKILL_ALIASES.values()]
    
    return skills


# # Normalize skills for each resume

# In[6]:


for resume in resume_dataset:
    resume["normalized_skills"] = normalize_skills(resume["skills"])


# # Deduplicating Skills

# In[7]:


def deduplicate_skills(skills):
    # Remove duplicates by converting to a set
    skills = list(set(skills))
    
    return skills

# Deduplicate skills for each resume
for resume in resume_dataset:
    resume["deduplicated_skills"] = deduplicate_skills(resume["normalized_skills"])


# # Building Vocabulary

# In[8]:


def build_vocabulary(resume_dataset):
    # Create a shared vocabulary from normalized, deduplicated resume skills
    vocabulary = set()
    for resume in resume_dataset:
        vocabulary.update(resume["deduplicated_skills"])
    
    # Sort alphabetically
    vocabulary = sorted(list(vocabulary))
    
    return vocabulary

vocabulary = build_vocabulary(resume_dataset)


# # Computing TF-IDF Vectors

# In[9]:


def compute_tf_idf(resume_dataset, vocabulary):
    # Compute TF-IDF vectors for resumes
    tf_idf_vectors = []
    for resume in resume_dataset:
        tf_idf_vector = []
        for skill in vocabulary:
            # Compute TF
            tf = 1 / len(resume["deduplicated_skills"]) if skill in resume["deduplicated_skills"] else 0
            
            # Compute IDF
            idf = math.log(10 / sum(1 for r in resume_dataset if skill in r["deduplicated_skills"]))
            
            # Compute TF-IDF
            tf_idf = tf * idf
            
            tf_idf_vector.append(tf_idf)
        
        tf_idf_vectors.append(tf_idf_vector)
    
    return tf_idf_vectors

tf_idf_vectors = compute_tf_idf(resume_dataset, vocabulary)


# # Building JD Vectors

# In[10]:


def build_jd_vectors(job_description_dataset, vocabulary):
    # Create binary vectors for JDs
    jd_vectors = []
    for jd in job_description_dataset:
        jd_vector = [1 if skill in jd["required_skills"] else 0 for skill in vocabulary]
        jd_vectors.append(jd_vector)
    
    return jd_vectors

jd_vectors = build_jd_vectors(job_description_dataset, vocabulary)


# # Computing Cosine Similarity and Rankings

# In[11]:


def compute_cosine_similarity(tf_idf_vectors, jd_vectors):
    # Compute cosine similarity

```python
import math
import re
import collections


# In[12]:


def compute_cosine_similarity(tf_idf_vectors, jd_vectors):
    # Compute cosine similarity

python
import math
import re
import collections


# In[13]:


def compute_cosine_similarity(tf_idf_vectors, jd_vectors):
    # Compute cosine similarity
    cosine_similarities = []
    for i, tf_idf_vector in enumerate(tf_idf_vectors):
        similarities = []
        for j, jd_vector in enumerate(jd_vectors):
            dot_product = sum(a * b for a, b in zip(tf_idf_vector, jd_vector))
            magnitude_tf_idf = math.sqrt(sum(a ** 2 for a in tf_idf_vector))
            magnitude_jd = math.sqrt(sum(a ** 2 for a in jd_vector))
            cosine_similarity = dot_product / (magnitude_tf_idf * magnitude_jd) if magnitude_tf_idf * magnitude_jd != 0 else 0
            similarities.append((j, cosine_similarity))
        cosine_similarities.append(similarities)
    return cosine_similarities



# In[14]:


# Example usage:
tf_idf_vectors = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
jd_vectors = [[1, 1, 1], [2, 2, 2], [3, 3, 3]]
cosine_similarities = compute_cosine_similarity(tf_idf_vectors, jd_vectors)
for i, similarities in enumerate(cosine_similarities):
    print(f"Resume {i+1} similarities:")
    for j, similarity in similarities:
        print(f"Job Description {j+1}: {similarity:.2f}")
    print()


# In[15]:


cosine_similarities = [...]  # list of lists, where each inner list contains the similarities for a job description

# Define a function to rank the candidates for each job description
def rank_candidates(similarities):
    ranked_candidates = []
    for i, similarity in enumerate(similarities):
        ranked_candidates.append((i, similarity))
    ranked_candidates.sort(key=lambda x: x[1], reverse=True)
    return ranked_candidates

# Rank the candidates for each job description
ranked_candidates_jd1 = rank_candidates(cosine_similarities[0])
ranked_candidates_jd2 = rank_candidates(cosine_similarities[1])
ranked_candidates_jd3 = rank_candidates(cosine_similarities[2])

# Select the top 3 candidates for each job description
top_3_jd1 = ranked_candidates_jd1[:3]
top_3_jd2 = ranked_candidates_jd2[:3]
top_3_jd3 = ranked_candidates_jd3[:3]

# Format the output to match the required submission format
jd1_output = ", ".join(f"{candidates[i][0]+1}({candidates[i][1]:.2f})" for i, candidates in enumerate(top_3_jd1))
jd2_output = ", ".join(f"{candidates[i][0]+1}({candidates[i][1]:.2f})" for i, candidates in enumerate(top_3_jd2))
jd3_output = ", ".join(f"{candidates[i][0]+1}({candidates[i][1]:.2f})" for i, candidates in enumerate(top_3_jd3))

# Print the formatted output
print(f"JD-1 Result: {jd1_output}")
print(f"JD-2 Result: {jd2_output}")
print(f"JD-3 Result: {jd3_output}")


# In[16]:


cosine_similarities = [...]  # list of lists, where each inner list contains the similarities for a job description

# Define a function to rank the candidates for each job description
def rank_candidates(similarities):
    ranked_candidates = []
    for i, similarity in enumerate(similarities):
        ranked_candidates.append((i, similarity))
    ranked_candidates.sort(key=lambda x: x[1], reverse=True)
    return ranked_candidates

# Rank the candidates for each job description
ranked_candidates_jd1 = rank_candidates(cosine_similarities[0])
ranked_candidates_jd2 = rank_candidates(cosine_similarities[1])
ranked_candidates_jd3 = rank_candidates(cosine_similarities[2])

# Select the top 3 candidates for each job description
top_3_jd1 = ranked_candidates_jd1[:3]
top_3_jd2 = ranked_candidates_jd2[:3]
top_3_jd3 = ranked_candidates_jd3[:3]

# Format the output to match the required submission format
jd1_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd1)
jd2_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd2)
jd3_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd3)

# Print the formatted output
print(f"JD-1 Result: {jd1_output}")
print(f"JD-2 Result: {jd2_output}")
print(f"JD-3 Result: {jd3_output}")


# In[17]:


Assume you have the cosine similarities computed earlier
cosine_similarities = [...]  # list of lists, where each inner list contains the similarities for a job description

Define a function to rank the candidates for each job description
def rank_candidates(similarities):
    ranked_candidates = []
    for i, similarity in enumerate(similarities):
        ranked_candidates.append((i, similarity))
    ranked_candidates.sort(key=lambda x: x[1], reverse=True)
    return ranked_candidates

Rank the candidates for each job description
rankedcandidatesjd1 = rankcandidates(cosinesimilarities[0])
rankedcandidatesjd2 = rankcandidates(cosinesimilarities[1])
rankedcandidatesjd3 = rankcandidates(cosinesimilarities[2])

Select the top 3 candidates for each job description
top3jd1 = rankedcandidatesjd1[:3]
top3jd2 = rankedcandidatesjd2[:3]
top3jd3 = rankedcandidatesjd3[:3]

Format the output to match the required submission format
jd1output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top3_jd1)
jd2output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top3_jd2)
jd3output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top3_jd3)

Print the formatted output
print(f"JD-1 Result: {jd1_output}")
print(f"JD-2 Result: {jd2_output}")
print(f"JD-3 Result: {jd3_output}")


# In[18]:


# Define the cosine similarities
cosine_similarities = [
    [(0, 0.9), (1, 0.8), (2, 0.7)],
    [(0, 0.6), (1, 0.5), (2, 0.4)],
    [(0, 0.3), (1, 0.2), (2, 0.1)]
]

# Rank the candidates for each job description
ranked_candidates_jd1 = cosine_similarities[0]
ranked_candidates_jd2 = cosine_similarities[1]
ranked_candidates_jd3 = cosine_similarities[2]

# Select the top 3 candidates for each job description
top_3_jd1 = sorted(ranked_candidates_jd1, key=lambda x: x[1], reverse=True)[:3]
top_3_jd2 = sorted(ranked_candidates_jd2, key=lambda x: x[1], reverse=True)[:3]
top_3_jd3 = sorted(ranked_candidates_jd3, key=lambda x: x[1], reverse=True)[:3]

# Format the output to match the required submission format
jd1_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd1)
jd2_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd2)
jd3_output = ", ".join(f"{candidate[0]+1}({candidate[1]:.2f})" for candidate in top_3_jd3)

# Print the formatted output
print(f"JD-1 Result: {jd1_output}")
print(f"JD-2 Result: {jd2_output}")
print(f"JD-3 Result: {jd3_output}")


# In[19]:


resumes = [
    {"id": 1, "name": "John Doe", "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": 2, "name": "Jane Smith", "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": 3, "name": "Bob Johnson", "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": 4, "name": "Alice Brown", "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": 5, "name": "Mike Davis", "skills": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": 6, "name": "Emily Taylor", "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": 7, "name": "Sarah Lee", "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": 8, "name": "David Kim", "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": 9, "name": "Olivia Martin", "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": 10, "name": "William White", "skills": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

# Define a function to print the top 3 resumes
def print_top_resumes(ranked_resumes, resumes):
    for i, job_description in enumerate(job_descriptions):
        print(f"Job Description {job_description['id']}:")
        for j in range(min(3, len(ranked_resumes[i]))):
            resume_id = ranked_resumes[i][j][0]
            resume_name = next(resume["name"] for resume in resumes if resume["id"] == resume_id + 1)
            print(f"Resume {resume_id + 1}: {resume_name} - {ranked_resumes[i][j][1]:.2f}")
        print()

# Main function
def main():
    # ... (rest of the code remains the same)

    # Rank the resumes
    ranked_resumes = rank_resumes(cosine_similarities)

    # Print the top 3 resumes
    print_top_resumes(ranked_resumes, resumes)

main()


# In[20]:


def rankresumes(cosinesimilarities):
    # Your implementation to rank resumes based on cosine similarities
    # For example:
    rankedresumes = sorted(cosinesimilarities, key=lambda x: x[1], reverse=True)
    return ranked_resumes

def printtopresumes(ranked_resumes, resumes):
    # Your implementation to print the top resumes
    pass

def main():
    # ... (rest of the code remains the same)

    # Rank the resumes
    rankedresumes = rankresumes(cosine_similarities)

    # Print the top 3 resumes
    printtopresumes(ranked_resumes, resumes)

main()


# In[21]:


def rank_resumes(cosine_similarities):
    # Your implementation to rank resumes based on cosine similarities
    # For example:
    ranked_resumes = sorted(cosine_similarities, key=lambda x: x[1], reverse=True)
    return ranked_resumes

# Define the print_top_resumes function
def print_top_resumes(ranked_resumes, resumes):
    # Your implementation to print the top resumes
    print("Top Resumes:")
    for i, resume in enumerate(ranked_resumes[:3]):
        print(f"{i+1}. {resume}")

# Define the main function
def main():
    # Example cosine similarities
    cosine_similarities = [(1, 0.8), (2, 0.7), (3, 0.9), (4, 0.6), (5, 0.5)]
    resumes = ["Resume 1", "Resume 2", "Resume 3", "Resume 4", "Resume 5"]

    # Rank the resumes
    ranked_resumes = rank_resumes(cosine_similarities)

    # Print the top 3 resumes
    print_top_resumes(ranked_resumes, resumes)

# Call the main function
main()


# In[22]:


def rank_resumes(cosine_similarities):
    # Sort the cosine similarities in descending order
    ranked_resumes = sorted(cosine_similarities, key=lambda x: x[1], reverse=True)
    return ranked_resumes

def print_top_resumes(ranked_resumes, resumes):
    # Print the top 3 resumes
    print("Top Resumes:")
    for i, resume in enumerate(ranked_resumes[:3]):
        print(f"{i+1}. {resumes[resume[0]-1]}")

def main():
    # Example cosine similarities
    cosine_similarities = [(1, 0.8), (2, 0.7), (3, 0.9), (4, 0.6), (5, 0.5)]
    resumes = ["Resume 1", "Resume 2", "Resume 3", "Resume 4", "Resume 5"]

    # Rank the resumes
    ranked_resumes = rank_resumes(cosine_similarities)

    # Print the top 3 resumes
    print_top_resumes(ranked_resumes, resumes)

main()


# In[ ]:




