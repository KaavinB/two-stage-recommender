"""Second stage: blended candidates, point-in-time ranker features and the XGBoost ranker.

``ranking.candidates`` loads PyTorch and FAISS (the two-tower retriever); ``ranking.train`` must
not, so that ranker training keeps every XGBoost thread (see ``retrieval/__init__.py``). This
package therefore imports none of its modules eagerly.
"""
