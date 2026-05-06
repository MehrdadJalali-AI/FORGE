MATCH (m:MOF)-[r:SIMILAR_TO]-(n:MOF)
WHERE m.filename IN $candidate_filenames
RETURN m.filename, m.mof_name, n.filename, n.mof_name, r.score
ORDER BY r.score DESC