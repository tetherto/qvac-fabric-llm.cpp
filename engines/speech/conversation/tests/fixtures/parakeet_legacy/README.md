# Legacy Parakeet headers

These headers are copied unchanged from Fabric commit
`40e3809befa914d68a25bfaaba477f7a49a11425`, before conversation added language
probe control. They compile the legacy client independently of current headers.
Keep this snapshot fixed: the shared-boundary test must represent an existing
binary, not a caller rebuilt with a modified public structure.
