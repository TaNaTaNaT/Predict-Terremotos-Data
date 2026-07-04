import boto3

s3 = boto3.client("s3")

response = s3.list_buckets()

print("Buckets encontrados:")
for b in response["Buckets"]:
    print(" -", b["Name"])
