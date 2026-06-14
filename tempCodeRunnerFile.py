conn = sqlite3.connect('attrition_db.db')
df.to_sql('employees', conn, if_exists='replace', index=False)

print("\n✅ Database created successfully!")
print("Total rows in database:", pd.read_sql("SELECT COUNT(*) as total FROM employees", conn).iloc[0,0])